<script lang="ts">
  import type { StopCheck } from "../lib/imaging";
  import type { StopSpec } from "../lib/types";
  import ExprField from "./ExprField.svelte";
  import NumberField from "./NumberField.svelte";

  let { s, index, errors, check, onchange, onremove }:
    { s: StopSpec; index: number; errors: Record<string, string>; check: StopCheck | null;
      onchange: (s: StopSpec) => void; onremove: () => void } = $props();
  const at = $derived(`stops[${index}]`);
  const axes = ["x", "y", "z"] as const;
  function setC(i: number, v: number) {
    const c = [...s.center] as [number, number, number];
    c[i] = v;
    onchange({ ...s, center: c });
  }
  const shapes = [
    { title: "iris, radius 5 mm", text: "step(0.005**2 - x**2 - y**2)", note: "sets the collection NA" },
    { title: "slit, 1 mm wide (along y)", text: "step(0.0005**2 - x**2)", note: "" },
    { title: "knife edge at angle a", text: "step(cos(0)*x + sin(0)*y)", note: "passes the side the normal (cos a, sin a) points to; change 0 to the angle in rad" },
    { title: "opaque disc, radius 1 mm", text: "step(x**2 + y**2 - 0.001**2)", note: "dark field: blocks the undeflected light" },
    { title: "graded knife over 1 mm", text: "0.5 + x/0.001", note: "brightness proportional to the shift (clipped to 0…1)" },
  ];
  const fmt = (v: number, unit: string) => (Number.isFinite(v) ? `${v.toPrecision(3)} ${unit}` : "—");
</script>

<div class="ed">
  <input class="name" value={s.name} onchange={(e) => onchange({ ...s, name: (e.target as HTMLInputElement).value })} />
  {#if errors[at]}<small class="error">{errors[at]}</small>{/if}
  {#each axes as a, i}
    <NumberField label={`centre ${a}`} value={s.center[i]} testid={`stop-center-${a}`} onchange={(v) => setC(i, v)} />
  {/each}
  <ExprField label="T(x, y) — transmission 0…1, x, y in metres from the centre" value={s.transmission}
    error={errors[`${at}.transmission`]} onchange={(v) => onchange({ ...s, transmission: v })} />
  <small class="muted">A thin plate: each ray crossing it keeps a fraction clip(T, 0, 1) of its power. step(u) is 1 where u &gt; 0. Changes apply immediately to the last run, no new run needed.</small>
  {#if check}
    <small class:warn={check.flagged} data-testid="stop-check">
      opening W ≈ {fmt(check.width * 1e3, "mm")}, diffraction spread λ/W ≈ {fmt(check.spread, "rad")}
      {#if check.median !== null}, median deflection by the object {fmt(check.median, "rad")}{/if}
      {#if check.flagged} — diffraction dominates here: the ray result is not trustworthy (heuristic){/if}
    </small>
  {/if}
  <details class="ref">
    <summary>Common stops</summary>
    {#each shapes as p}
      <div class="p">
        <div class="head"><strong>{p.title}</strong><button onclick={() => onchange({ ...s, transmission: p.text })}>use</button></div>
        <code>{p.text}</code>
        {#if p.note}<small class="muted">{p.note}</small>{/if}
      </div>
    {/each}
  </details>
  <button class="danger" onclick={onremove}>delete stop</button>
</div>

<style>
  .ed { display: flex; flex-direction: column; gap: 4px; }
  .name { font-weight: 600; }
  .warn { color: var(--warn); }
  .ref { border-top: 1px solid var(--line); padding-top: 6px; }
  .p { display: flex; flex-direction: column; gap: 2px; margin: 6px 0; }
  .head { display: flex; justify-content: space-between; }
  code { font-size: 11px; word-break: break-all; }
  .danger { color: var(--error); }
</style>
