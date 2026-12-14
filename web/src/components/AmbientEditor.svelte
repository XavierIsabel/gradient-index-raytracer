<script lang="ts">
  import type { AmbientSpec, EosEntry, Material, Species } from "../lib/types";
  import ExprField from "./ExprField.svelte";
  import RangeChips from "./RangeChips.svelte";
  import SpeciesEditor from "./SpeciesEditor.svelte";
  let { a, materials, eos, errors, warnings, nAmbient, onchange }:
    { a: AmbientSpec; materials: Material[]; eos: EosEntry[]; errors: Record<string, string>;
      warnings: Record<string, string>; nAmbient: number | null;
      onchange: (a: AmbientSpec) => void } = $props();
  const newSpecies = $derived<Species>({
    label: "air", rho: "1.2", rho_file: "", rho_valid: [], rho_source: "", K: "", K_valid: [], K_source: "",
    K_assumes_rho: "", ...(materials.find((m) => m.key === "air")?.fill ?? {}),
  } as Species);
</script>

<div class="ed">
  <strong>Ambient medium</strong>
  <div class="mode">
    <label><input type="radio" checked={a.mode === "index"} onchange={() => onchange({ ...a, mode: "index" })} /> index</label>
    <label><input type="radio" checked={a.mode === "species"} onchange={() => onchange({ ...a, mode: "species" })} /> matter (ρ, K)</label>
  </div>
  <ExprField label="T (K)" value={a.T} error={errors["ambient.T"]} onchange={(v) => onchange({ ...a, T: v })} />
  <ExprField label="p (Pa)" value={a.p} error={errors["ambient.p"]} onchange={(v) => onchange({ ...a, p: v })} />
  {#if a.mode === "index"}
    <ExprField label="n(lam, T, p)" value={a.n} error={errors["ambient.n"]} onchange={(v) => onchange({ ...a, n: v })} />
    <RangeChips ranges={a.n_valid} source={a.n_source} error={errors["ambient.n_valid"]} warning={warnings["ambient.n_valid"]}
      onchange={(r) => onchange({ ...a, n_valid: r })} />
  {:else}
    {#each a.species as sp, j}
      <SpeciesEditor {sp} {materials} {eos} {errors} {warnings} path={`ambient.species[${j}]`}
        onchange={(s) => onchange({ ...a, species: a.species.map((o, k) => (k === j ? s : o)) })}
        onremove={a.species.length > 1 ? () => onchange({ ...a, species: a.species.filter((_, k) => k !== j) }) : undefined} />
    {/each}
    <button data-testid="ambient-add-species" onclick={() => onchange({ ...a, species: [...a.species, { ...newSpecies }] })}>+ species</button>
    {#if errors["ambient.species"]}<small class="error">{errors["ambient.species"]}</small>{/if}
  {/if}
  <small class="muted">the ambient must be uniform (numbers, or expressions of lam)</small>
  {#if nAmbient !== null}<small class="muted">n_amb = {nAmbient.toFixed(8)} at the shown line</small>{/if}
</div>

<style>.ed { display: flex; flex-direction: column; gap: 4px; } .mode { display: flex; gap: 10px; }</style>
