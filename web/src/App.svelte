<script lang="ts">
  import { onMount, untrack } from "svelte";
  import { fetchPixelSlice, fetchPreview, getJSON, putJSON, runSpec } from "./lib/api";
  import { maxAbs, maxAbsInRect } from "./lib/colormap";
  import { History } from "./lib/history";
  import type { ComponentSpec, EosEntry, LinePath, Material, PresetInfo, Preview, RunResult, SavedInfo, Selection, Spec, StopSpec, Vec3 } from "./lib/types";
  import { rgbCss } from "./lib/spectrum";
  import { loadSplit, saveSplit, splitAt } from "./lib/split";
  import { sliceAtZ } from "./lib/volume";
  import { pixelRequest, type PixelWindow } from "./lib/raster";
  import { adoptBuiltBoxes, componentsWithErrors } from "./lib/scene";
  import { computeImaging, decodeRun, type LiveStop, type RunData } from "./lib/imaging";
  import { compileTransmission } from "./lib/expr";
  import { shadeLabel, warningsByPath, type Shade } from "./lib/thermo";
  import SensorView, { type SensorTab } from "./components/SensorView.svelte";
  import ColorBar from "./components/ColorBar.svelte";
  import CrossSection from "./components/CrossSection.svelte";
  import SideView from "./components/SideView.svelte";
  import Sidebar from "./components/Sidebar.svelte";
  import TopBar from "./components/TopBar.svelte";

  let spec = $state<Spec | null>(null);
  let selection = $state<Selection>({ kind: "ambient" });
  let preview = $state<Preview | null>(null);
  let previewCount = $state(0);
  let errors = $state<Record<string, string>>({});
  let materials = $state<Material[]>([]);
  let eos = $state<EosEntry[]>([]);
  let presets = $state<PresetInfo[]>([]);
  let saved = $state<SavedInfo[]>([]);
  let yCut = $state(0);
  let cursorZ = $state<number | null>(null);
  let lastZ = $state(0);
  // accurate images at canvas resolution, valid while their key matches the current one
  type Exact = { key: string; win: PixelWindow; values: Float32Array; reference: number };
  let sideExact = $state.raw<Exact | null>(null);
  let csExact = $state.raw<Exact | null>(null);
  let shadeSpec = $state.raw<Spec | null>(null); // the spec the preview was computed for
  let sideSize = $state<[number, number] | null>(null);
  let csSize = $state<number | null>(null);
  let run = $state<RunResult | null>(null);
  let stale = $state(false);
  let running = $state(false);
  let saveState = $state("");
  let showRays = $state(true);
  let runData = $state.raw<RunData[] | null>(null); // one per wavelength line
  let line = $state(0); // the line the scene's shading shows
  let shade = $state<Shade>("n"); // the quantity the scene's shading shows (n, T or p minus ambient)
  // what the shown preview holds (the toggle may be ahead of it while a preview is on its way)
  const shown = $derived<Shade>(preview?.quantity ?? shade);
  const fieldWarnings = $derived(warningsByPath(preview?.field_warnings ?? []));
  let sensorLine = $state<number | "all">(0);
  let split = $state(loadSplit()); // the scene's share of the width; the sensor has the rest
  $effect(() => saveSplit(split));
  let splitRow = $state<HTMLDivElement>();
  function dragDivider(e: PointerEvent) {
    const el = e.currentTarget as HTMLElement;
    el.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const r = splitRow!.getBoundingClientRect();
      split = splitAt(ev.clientX, r.left, r.width);
    };
    const up = () => { el.removeEventListener("pointermove", move); el.removeEventListener("pointerup", up); };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
  }
  let sensorTab = $state<SensorTab>("object");
  let stopDraft = $state<{ i: number; center: Vec3 } | null>(null);

  // Stops are applied in the browser to the last run: they never need a new run, so
  // changing them does not make the run outdated.
  const withoutStops = (s: Spec) => JSON.stringify({ ...$state.snapshot(s), stops: [] });
  const effStops = $derived<StopSpec[]>(spec ? spec.stops.map((s, i) =>
    stopDraft && stopDraft.i === i ? { ...s, center: stopDraft.center } : s) : []);
  const compiledStops = $derived.by(() => {
    const errs: Record<string, string> = {};
    const live: LiveStop[] = effStops.map((s, i) => {
      let f: LiveStop["f"] = () => 1; // an invalid formula lets everything through until fixed
      try { f = compileTransmission(s.transmission); } catch (e) { errs[`stops[${i}].transmission`] = (e as Error).message; }
      if (errors[`stops[${i}]`]) f = () => 1; // e.g. inside a component: left out until fixed
      return { name: s.name, z: s.center[2], cx: s.center[0], cy: s.center[1], f };
    });
    return { live, errs };
  });
  const allErrors = $derived({ ...errors, ...compiledStops.errs });
  const imagings = $derived(runData && run
    ? runData.map((d, i) => computeImaging(d, compiledStops.live, run!.lines[i]?.lam ?? 550e-9)) : null);
  // the imaging shown with the scene and in the sensor view (the first line for "all lines")
  const imaging = $derived(imagings ? imagings[sensorLine === "all" ? 0 : Math.min(sensorLine, imagings.length - 1)] : null);
  const multi = $derived((run?.lines.length ?? 0) > 1);
  // interleaved ray by ray, so that no line is drawn over all the others
  const paths = $derived<LinePath[] | null>(run
    ? run.lines.flatMap((l, i) => l.paths.map((p) => ({ ...p, line: i, lam: l.lam })))
        .sort((a, b) => a.ray - b.ray || a.line - b.line) : null);
  const sensorLines = $derived(run && imagings && runData
    ? run.lines.map((l, i) => ({ lam: l.lam, imaging: imagings[i], data: runData![i] })) : []);
  const pinned = $derived(selection.kind === "stop" && compiledStops.live[selection.index]
    ? { index: selection.index, stop: compiledStops.live[selection.index] } : null);
  const errored = $derived(componentsWithErrors(allErrors));
  // the badge: the trace's own checks (from the run) plus the stop checks, which follow
  // the stops live
  const problems = $derived(!run ? [] : [
    ...run.lines.flatMap((l) => l.trace_problems.map((p) => (multi ? `${(l.lam * 1e9).toFixed(1)} nm: ${p}` : p))),
    ...(imaging?.checks.filter((c) => c.flagged).map((c) => `stop ${c.name}: diffraction dominates (λ/W > deflection)`) ?? []),
    ...(imaging && imaging.object.effect.turnedBack ? [`${imaging.object.effect.turnedBack} rays travel backwards in z`] : []),
  ]);
  const history = new History();
  let previewSeq = 0;
  const EXACT_DELAY = 150; // ms without changes before an accurate image is requested

  // Colour scale: the selected component's own max |n − n_amb| (so a weak plume stays
  // visible next to glass), else the whole preview's.
  const scaleInfo = $derived.by(() => {
    if (!preview || !spec) return { scale: 1, note: "" };
    const all = Math.max(1e-12, maxAbs(preview.side.data, preview.volume.data));
    const c = selection.kind === "component" ? spec.components[selection.index] : undefined;
    if (!c) return { scale: all, note: "whole scene" };
    const [rows, cols] = preview.side.shape;
    const grid = { rows, cols, h0: preview.lo[2], h1: preview.hi[2], v0: preview.lo[0], v1: preview.hi[0] };
    const own = maxAbsInRect(preview.side.data, grid, {
      h0: c.center[2] - c.size[2] / 2, h1: c.center[2] + c.size[2] / 2,
      v0: c.center[0] - c.size[0] / 2, v1: c.center[0] + c.size[0] / 2,
    });
    return own > 0 ? { scale: own, note: `scaled to ${c.name}` } : { scale: all, note: "whole scene" };
  });
  const scale = $derived(scaleInfo.scale);
  const sliceZ = $derived(pinned ? pinned.stop.z : (cursorZ ?? lastZ));
  const coarseSlice = $derived(preview ? sliceAtZ(preview.volume, preview.lo[2], preview.hi[2], sliceZ) : null);

  // Accurate images: the plotted window at device-pixel resolution, requested once the
  // preview, the cut and the canvas size have stayed the same for EXACT_DELAY.
  const dpr = () => (typeof devicePixelRatio === "number" && devicePixelRatio > 0 ? devicePixelRatio : 1);
  const sideReq = $derived(preview && sideSize ? pixelRequest({ h0: preview.lo[2], h1: preview.hi[2],
    v0: preview.lo[0], v1: preview.hi[0], width: sideSize[0], height: sideSize[1] }, dpr()) : null);
  const csReq = $derived(preview && csSize ? pixelRequest({ h0: preview.lo[0], h1: preview.hi[0],
    v0: preview.lo[1], v1: preview.hi[1], width: csSize, height: csSize }, dpr()) : null);
  const sideKey = $derived(sideReq && preview ? `${previewCount}|${preview.quantity}|${JSON.stringify(sideReq)}` : "");
  const csKey = $derived(csReq && preview ? `${previewCount}|${preview.quantity}|${sliceZ}|${JSON.stringify(csReq)}` : "");
  const sideImage = $derived(sideExact && sideExact.key === sideKey ? sideExact : null);
  const csImage = $derived(csExact && csExact.key === csKey ? csExact : null);
  function requestExact(key: string, req: PixelWindow | null, plane: "xz" | "xy", cut: number,
                        current: () => string, done: (e: Exact) => void) {
    // the preview's own line and quantity, so that the accurate image matches the coarse one
    const s = shadeSpec, q = preview?.quantity ?? "n", ln = line;
    if (!req || !s || !key) return;
    const t = setTimeout(async () => {
      const r = await fetchPixelSlice(s, plane, cut, req, ln, q).catch(() => null);
      if (r?.ok && current() === key) done({ key, ...r.data });
    }, EXACT_DELAY);
    return () => clearTimeout(t);
  }
  $effect(() => {
    if (sideImage || !preview) return;
    return requestExact(sideKey, sideReq, "xz", preview.y_cut, () => sideKey, (e) => (sideExact = e));
  });
  $effect(() => {
    if (csImage) return;
    return requestExact(csKey, csReq, "xy", sliceZ, () => csKey, (e) => (csExact = e));
  });

  // the shown line and quantity: refresh the preview when they change; keep the line valid when lines go
  $effect(() => { if (spec && line >= spec.wavelengths.length) line = 0; });
  $effect(() => { void line; void shade; untrack(() => { if (spec) refresh(spec); }); });

  async function refresh(s: Spec) {
    const seq = ++previewSeq;
    const r = await fetchPreview(s, yCut, line, shade);
    if (seq !== previewSeq) return;
    if (r.ok) {
      // file components with a fixed spacing: take the size the server built
      const adopted = spec === s ? adoptBuiltBoxes(s.components, r.data.boxes) : null;
      if (adopted) spec = { ...s, components: adopted };
      shadeSpec = $state.snapshot(adopted ? spec : s) as Spec;
      preview = r.data; errors = {}; previewCount++;
      if (cursorZ === null) lastZ = (r.data.lo[2] + r.data.hi[2]) / 2;
    } else {
      errors = Object.fromEntries(r.errors.map((e) => [e.path, e.message]));
    }
  }

  function commit(s: Spec) {
    const before = spec;
    if (spec) history.push(JSON.stringify(spec));
    spec = s;
    if (run && (!before || withoutStops(before) !== withoutStops(s))) stale = true;
    saveState = "";
    refresh(s);
  }

  function load(s: Spec) {
    spec = s; selection = s.components.length ? { kind: "component", index: 0 } : { kind: "ambient" };
    run = null; runData = null; stale = false; stopDraft = null; refresh(s);
  }

  async function loadPreset(key: string) {
    const r = await getJSON<Spec>(`/api/presets/${key}`);
    if (r.ok) load(r.data);
  }

  onMount(async () => {
    const [m, q, p, sv] = await Promise.all([getJSON<Material[]>("/api/materials"), getJSON<EosEntry[]>("/api/eos"),
      getJSON<PresetInfo[]>("/api/presets"), getJSON<SavedInfo[]>("/api/specs")]);
    if (m.ok) materials = m.data;
    if (q.ok) eos = q.data;
    if (p.ok) presets = p.data;
    if (sv.ok) saved = sv.data;
    const key = new URLSearchParams(location.search).get("preset") ?? "ray_bending_bump";
    await loadPreset(key);
  });

  function onCursor(z: number | null) {
    cursorZ = z;
    if (z !== null) lastZ = z;
  }

  function addComponent() {
    if (!spec || !preview) return;
    const mid = preview.lo.map((l, i) => (l + preview!.hi[i]) / 2) as [number, number, number];
    const c: ComponentSpec = {
      name: `component ${spec.components.length + 1}`, center: mid, size: [0.01, 0.01, 0.01], ramp: 1e-3,
      T: "293.15", T_file: "", p: "101325", p_file: "",
      mode: "species", species: [{ label: "air", rho_valid: [], rho_source: "", K: "", K_valid: [], K_source: "",
        K_assumes_rho: "", ...(materials.find((m) => m.key === "air")?.fill ?? {}),
        rho: "1.225*(1 + 0.2*exp(-(x**2 + y**2 + z**2)/(2*0.002**2)))", rho_file: "" }],
      n: "1.0", n_valid: [], n_source: "", file: "", spacing: null, under_test: false,
      shape: "box", front: "", back: "", region: "", surface: "smooth", reference: null,
    };
    const s = structuredClone($state.snapshot(spec)) as Spec;
    s.components.push(c);
    commit(s);
    selection = { kind: "component", index: s.components.length - 1 };
  }

  function addStop() {
    if (!spec) return;
    const ends = spec.components.map((c) => c.center[2] + c.size[2] / 2);
    const zDet = spec.detector.center[2];
    const after = ends.filter((z) => z < zDet);
    const z0 = after.length ? Math.max(...after) : spec.source.center[2];
    const s = structuredClone($state.snapshot(spec)) as Spec;
    s.stops.push({ name: `stop ${s.stops.length + 1}`, center: [0, 0, (z0 + zDet) / 2],
      transmission: "step(0.005**2 - x**2 - y**2)" });
    commit(s);
    selection = { kind: "stop", index: s.stops.length - 1 };
  }

  async function save(overwrite = false) {
    if (!spec) return;
    const r = await putJSON<{ path: string }>(`/api/specs/${encodeURIComponent(spec.name)}${overwrite ? "?overwrite=true" : ""}`, $state.snapshot(spec));
    if (r.ok) { saveState = `saved ${r.data.path}`; const sv = await getJSON<SavedInfo[]>("/api/specs"); if (sv.ok) saved = sv.data; }
    else if (r.status === 409) saveState = "exists";
    else saveState = r.errors.map((e) => e.message).join("; ");
  }

  async function doRun() {
    if (!spec || running) return;
    running = true;
    const sentSpec = $state.snapshot(spec) as Spec;
    const sent = withoutStops(sentSpec);
    const r = await runSpec(sentSpec).catch(() => null);
    running = false;
    if (!r) { errors = { "": "the run request failed (is `grinray serve` still running?)" }; return; }
    // edits made while the run was going make its rays outdated
    if (r.ok) {
      run = r.data;
      runData = r.data.lines.map((l) => decodeRun({ ...l, planes_z: r.data.planes_z }));
      if (sensorLine !== "all" && sensorLine >= r.data.lines.length) sensorLine = 0;
      stale = withoutStops(spec) !== sent;
    }
    else errors = Object.fromEntries(r.errors.map((e) => [e.path, e.message]));
  }

  function key(e: KeyboardEvent) {
    const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement;
    if (!spec || typing) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      const cur = JSON.stringify(spec);
      const snap = e.shiftKey ? history.redo(cur) : history.undo(cur);
      if (snap) {
        const next = JSON.parse(snap) as Spec;
        if (run && withoutStops(next) !== withoutStops(spec)) stale = true;
        spec = next; refresh(next);
      }
    } else if ((e.key === "Delete" || e.key === "Backspace") && selection.kind === "stop") {
      const s = structuredClone($state.snapshot(spec)) as Spec;
      s.stops.splice(selection.index, 1);
      selection = { kind: "ambient" };
      commit(s);
    } else if ((e.key === "Delete" || e.key === "Backspace") && selection.kind === "component") {
      const s = structuredClone($state.snapshot(spec)) as Spec;
      s.components.splice(selection.index, 1);
      selection = { kind: "ambient" };
      commit(s);
    }
  }
</script>

<svelte:window onkeydown={key} />

{#if spec}
  <div class="app">
    <TopBar name={spec.name} {presets} {saved} {running} {run} {stale} {saveState} {problems}
      onname={(n) => commit({ ...($state.snapshot(spec) as Spec), name: n })}
      onpreset={loadPreset}
      onopen={async (n) => { const r = await getJSON<Spec>(`/api/specs/${n}`); if (r.ok) load(r.data); }}
      onsave={() => save(false)} onoverwrite={() => save(true)} onrun={doRun}
      onoptions={() => (selection = { kind: "options" })} bind:showRays bind:split />
    <div class="main">
      <Sidebar {spec} {selection} {materials} {eos} errors={allErrors} warnings={fieldWarnings} nAmbient={preview?.n_ambient ?? null}
        sceneWarnings={preview?.warnings ?? []} checks={imaging?.checks ?? []} onchange={commit}
        onselect={(s) => (selection = s)} onadd={addComponent} onaddstop={addStop} />
      <section class="views">
        <div class="side">
          <div class="split" bind:this={splitRow} data-testid="split-row">
            <div class="scenepane" style:flex-basis={`${split * 100}%`} style:display={split === 0 ? "none" : "block"}>
            <SideView {spec} {preview} {yCut} shade={shown} exact={sideImage} req={sideReq}
              shadeComps={shadeSpec?.components ?? []} onsize={(w, h) => (sideSize = [w, h])} {selection} {paths} {multi} {stale} {scale} {previewCount} {errored} {showRays}
              stopCenters={effStops.map((s) => s.center)} rayFactors={imagings?.map((m) => m.object.effect.factor) ?? []}
              blockedBys={imagings?.map((m) => m.object.effect.blockedBy) ?? []}
              onselect={(s) => (selection = s)} oncommit={commit} oncursor={onCursor}
              onstopdraft={(i, c) => (stopDraft = c ? { i, center: c } : null)} />
          </div>
            <div class="divider" data-testid="split-divider" role="separator" aria-orientation="vertical"
              title="drag to share the screen between the scene and the sensor" onpointerdown={dragDivider}></div>
            <div class="sensorpane" data-testid="sensor-pane" style:display={split === 1 ? "none" : "block"}>
              <SensorView {imaging} lines={sensorLines} bind:line={sensorLine} sensor={runData?.[0]?.sensor ?? null} bind:tab={sensorTab} big />
            </div>
          </div>
        </div>
        <div class="bottom">
          <CrossSection {spec} {preview} shade={shown} coarse={coarseSlice} exact={csImage} req={csReq}
            shadeComps={shadeSpec?.components ?? []} onsize={(n) => (csSize = n)} z={sliceZ} {yCut} {scale} {selection} {paths} {multi} {stale} {showRays}
            {pinned} stopXY={pinned && imaging ? imaging.object.effect.crossings[pinned.index] : null}
            stopBlocked={imaging?.object.effect.blockedBy ?? null}
            onselect={(s) => (selection = s)} oncommit={commit}
            onycut={(y) => { yCut = y; if (spec) refresh(spec); }}
            onstopdraft={(i, c) => (stopDraft = c ? { i, center: c } : null)} />
          <div class="scalecol">
            <div class="shades" title="what the scene's shading shows">
              {#each ["n", "T", "p"] as const as q}
                <button data-testid={`shade-${q}`} class:on={shade === q} onclick={() => (shade = q)}>{q}</button>
              {/each}
            </div>
            {#if spec.wavelengths.length > 1}
              <select data-testid="line-select" title="the wavelength line the shading shows" value={line}
                onchange={(e) => (line = Number((e.target as HTMLSelectElement).value))}>
                {#each spec.wavelengths as l, i}<option value={i} style:color={rgbCss(l.lam)}>{(l.lam * 1e9).toFixed(1)} nm</option>{/each}
              </select>
            {/if}
            <ColorBar {scale} note={scaleInfo.note} label={shadeLabel(shown)} />
          </div>
        </div>
      </section>
    </div>
  </div>
{:else}
  <p class="muted" style="padding:1em">loading…</p>
{/if}

<style>
  .app { display: flex; flex-direction: column; height: 100vh; }
  .main { flex: 1; display: flex; min-height: 0; }
  .views { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  .scalecol { display: flex; flex-direction: column; gap: 4px; }
  .shades { display: flex; gap: 2px; }
  .shades button { font-size: 12px; padding: 1px 8px; }
  .shades .on { border-color: var(--accent); color: var(--accent); }
  .side { flex: 1; min-height: 0; }
  .split { display: flex; height: 100%; min-width: 0; }
  .scenepane { flex: 0 1 auto; min-width: 0; height: 100%; position: relative; }
  .sensorpane { flex: 1 1 0; min-width: 0; height: 100%; padding: 8px; background: var(--bg); }
  .divider { flex: none; width: 6px; cursor: col-resize; background: var(--line); touch-action: none; }
  .divider:hover { background: var(--accent); }
  .bottom { height: 260px; flex: none; display: flex; gap: 12px; padding: 8px; border-top: 1px solid var(--line); background: var(--panel); }
</style>
