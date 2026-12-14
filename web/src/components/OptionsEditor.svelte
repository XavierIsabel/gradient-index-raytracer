<script lang="ts">
  import { COMMON_LINES } from "../lib/lines";
  import { rgbCss } from "../lib/spectrum";
  import type { Line, Spec } from "../lib/types";
  import NumberField from "./NumberField.svelte";
  let { spec, onchange }: { spec: Spec; onchange: (s: Spec) => void } = $props();
  const o = $derived(spec.options);
  const set = (key: string, v: number | null) => onchange({ ...spec, options: { ...spec.options, [key]: v } });
  const setLines = (lines: Line[]) => onchange({ ...spec, wavelengths: lines });
  const setLine = (i: number, l: Line) => setLines(spec.wavelengths.map((o, k) => (k === i ? l : o)));
  let cpText = $state("");
  $effect(() => { cpText = spec.checkpoints.map((z) => +(z * 1e3).toPrecision(6)).join(", "); });
  let cpError = $state("");
  function commitCheckpoints() {
    const parts = cpText.split(/[,\s]+/).filter(Boolean).map(Number);
    if (parts.some((v) => !Number.isFinite(v))) { cpError = "numbers in mm, separated by commas"; return; }
    cpError = "";
    onchange({ ...spec, checkpoints: parts.map((v) => v * 1e-3).sort((a, b) => a - b) });
  }
</script>

<div class="ed">
  <strong>Trace settings</strong>
  <span>wavelength lines (vacuum λ)</span>
  {#each spec.wavelengths as l, i (i)}
    <div class="line" data-testid="line-row">
      <span class="dot" style:background={rgbCss(l.lam)}></span>
      <NumberField label="λ" value={l.lam} scale={1e9} unit="nm" onchange={(v) => setLine(i, { ...l, lam: v })} />
      <NumberField label="weight" value={l.weight} scale={1} unit="" onchange={(v) => setLine(i, { ...l, weight: v })} />
      <button title="remove this line" disabled={spec.wavelengths.length === 1}
        onclick={() => setLines(spec.wavelengths.filter((_, k) => k !== i))}>✕</button>
    </div>
  {/each}
  <div class="row">
    <button data-testid="line-add" onclick={() => setLines([...spec.wavelengths, { lam: 550e-9, weight: 1 }])}>+ line</button>
    <select data-testid="common-lines" value="" onchange={(e) => {
      const c = COMMON_LINES.find((x) => x.title === (e.target as HTMLSelectElement).value);
      (e.target as HTMLSelectElement).value = "";
      if (c) setLines(c.lines.map((l) => ({ ...l })));
    }}>
      <option value="" disabled>Common lines…</option>
      {#each COMMON_LINES as c}<option value={c.title}>{c.title}</option>{/each}
    </select>
  </div>
  <small class="muted">Every line is traced with the same rays; weights are kept for spectra.</small>
  <label class="cp">
    <span>checkpoint planes z (mm)</span>
    <input value={cpText} oninput={(e) => (cpText = (e.target as HTMLInputElement).value)}
      onblur={commitCheckpoints} onkeydown={(e) => e.key === "Enter" && commitCheckpoints()} />
    {#if cpError}<small class="error">{cpError}</small>{/if}
    <small class="muted">Planes where ray positions are compared to detect crossings and caustics (check c).</small>
  </label>
  <NumberField label="η limit (a)" value={Number(o.eta_max)} scale={1} unit="" onchange={(v) => set("eta_max", v)} />
  <NumberField label="min phase (b)" value={Number(o.diffraction_phase_min)} scale={1} unit="rad" onchange={(v) => set("diffraction_phase_min", v)} />
  <NumberField label="caustic (c)" value={Number(o.caustic_tol)} scale={1} unit="" onchange={(v) => set("caustic_tol", v)} />
  <NumberField label="noise (d)" value={Number(o.noise_max)} scale={1} unit="" onchange={(v) => set("noise_max", v)} />
  <NumberField label="max steps" value={Number(o.max_iterations)} scale={1} unit="" step="1" onchange={(v) => set("max_iterations", Math.round(v))} />
  <small class="muted">Tolerances default to λ/1000 (path length) and λ/100 (position) of each line over a whole ray.</small>
</div>

<style>
  .ed { display: flex; flex-direction: column; gap: 4px; }
  .cp { display: flex; flex-direction: column; gap: 2px; }
  .line, .row { display: flex; gap: 4px; align-items: center; }
  .dot { width: 10px; height: 10px; border-radius: 50%; flex: none; }
</style>
