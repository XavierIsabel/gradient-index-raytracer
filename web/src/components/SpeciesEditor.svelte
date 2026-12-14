<script lang="ts">
  import type { EosEntry, Material, Species } from "../lib/types";
  import ExprField from "./ExprField.svelte";
  import RangeChips from "./RangeChips.svelte";
  let { sp, path, materials, eos, errors, warnings, onchange, onremove }:
    { sp: Species; path: string; materials: Material[]; eos: EosEntry[]; errors: Record<string, string>;
      warnings: Record<string, string>; onchange: (s: Species) => void; onremove?: () => void } = $props();
  const groups = ["gas", "water", "solid", "constant"];
</script>

<div class="sp">
  <div class="row">
    <input class="label" value={sp.label} title="label"
      onchange={(e) => onchange({ ...sp, label: (e.target as HTMLInputElement).value })} />
    {#if onremove}<button title="remove species" onclick={onremove}>✕</button>{/if}
  </div>
  <div class="row">
    <select data-testid="material-menu" value="" title="fill K (and the paired ρ) from a published formula"
      onchange={(e) => {
        const m = materials.find((x) => x.key === (e.target as HTMLSelectElement).value);
        (e.target as HTMLSelectElement).value = "";
        if (m) onchange({ ...sp, ...m.fill });
      }}>
      <option value="" disabled>Material…</option>
      {#each materials as m}<option value={m.key}>{m.name}</option>{/each}
    </select>
    <select data-testid="eos-menu" value="" title="fill ρ(T, p) from an equation of state"
      onchange={(e) => {
        const q = eos.find((x) => x.key === (e.target as HTMLSelectElement).value);
        (e.target as HTMLSelectElement).value = "";
        if (q) onchange({ ...sp, ...q.fill });
      }}>
      <option value="" disabled>Equation of state…</option>
      {#each groups as g}
        <optgroup label={g}>
          {#each eos.filter((q) => q.group === g) as q}<option value={q.key}>{q.name}</option>{/each}
        </optgroup>
      {/each}
    </select>
  </div>
  <ExprField label="K(lam, T, p) m³/kg" value={sp.K} error={errors[`${path}.K`]}
    onchange={(v) => onchange({ ...sp, K: v })} />
  <RangeChips ranges={sp.K_valid} source={sp.K_source} error={errors[`${path}.K_valid`]} warning={warnings[`${path}.K_valid`]}
    onchange={(r) => onchange({ ...sp, K_valid: r })} />
  <input class="source" placeholder="source of K" value={sp.K_source}
    onchange={(e) => onchange({ ...sp, K_source: (e.target as HTMLInputElement).value })} />
  {#if sp.rho_file}
    <small>density from file <code>{sp.rho_file}</code></small>
    {#if errors[`${path}.rho_file`]}<small class="error">{errors[`${path}.rho_file`]}</small>{/if}
  {:else}
    <ExprField label="ρ(x, y, z, T, p) kg/m³" value={sp.rho} error={errors[`${path}.rho`]}
      onchange={(v) => onchange({ ...sp, rho: v })} />
    {#if warnings[`${path}.rho`]}<small class="warn" data-testid="field-warning">{warnings[`${path}.rho`]}</small>{/if}
    {#if sp.rho_valid.length || sp.rho_source}
      <RangeChips ranges={sp.rho_valid} source={sp.rho_source} warning={warnings[`${path}.rho_valid`]}
        onchange={(r) => onchange({ ...sp, rho_valid: r })} />
    {/if}
  {/if}
</div>

<style>
  .sp { display: flex; flex-direction: column; gap: 4px; padding: 6px; border: 1px solid var(--line); border-radius: 4px; }
  .row { display: flex; gap: 4px; } .row select { flex: 1; min-width: 0; } .label { flex: 1; min-width: 0; }
  .source { font-size: 11px; }
  .warn { color: var(--warn); font-size: 12px; }
</style>
