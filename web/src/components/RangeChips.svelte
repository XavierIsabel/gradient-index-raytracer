<script lang="ts">
  import { formatRange, parseRange } from "../lib/lines";
  import type { Range } from "../lib/types";
  let { ranges, source = "", error = "", warning = "", onchange }:
    { ranges: Range[]; source?: string; error?: string; warning?: string; onchange: (r: Range[]) => void } = $props();
  let bad = $state(-1);
  function commit(i: number, text: string) {
    const r = parseRange(text);
    if (!r) { bad = i; return; }
    bad = -1;
    if (formatRange(r) !== formatRange(ranges[i])) onchange(ranges.map((o, k) => (k === i ? r : o)));
  }
</script>

<div class="chips" title={source ? `source: ${source}` : "no source stated"}>
  <span class="muted">valid for</span>
  {#each ranges as r, i (i)}
    <span class="chip">
      <input data-testid="range-chip" value={formatRange(r)} class:bad={bad === i}
        size={formatRange(r).length}
        onblur={(e) => commit(i, (e.target as HTMLInputElement).value)}
        onkeydown={(e) => e.key === "Enter" && commit(i, (e.target as HTMLInputElement).value)} />
      <button title="remove this range" onclick={() => onchange(ranges.filter((_, k) => k !== i))}>✕</button>
    </span>
  {/each}
  <button title="add a range (edit it: λ … nm, T … K, p … Pa)"
    onclick={() => onchange([...ranges, { var: "lam", min: 550e-9, max: 550e-9 }])}>+</button>
</div>
{#if bad >= 0}<small class="error">write e.g. "λ 400–700 nm", "T 280–300 K" or "p 9e4–1.1e5 Pa"</small>{/if}
{#if error}<small class="error">{error}</small>{/if}
{#if warning}<small class="warn" data-testid="field-warning">{warning}</small>{/if}

<style>
  .chips { display: flex; flex-wrap: wrap; gap: 3px; align-items: center; }
  .chip { display: inline-flex; border: 1px solid var(--line); border-radius: 10px; padding: 0 2px 0 6px; }
  .chip input { border: none; background: transparent; font-size: 11px; padding: 1px 0; }
  .chip input.bad { color: #c33; }
  .warn { color: var(--warn); font-size: 12px; }
  .chip button, .chips > button { border: none; background: transparent; padding: 0 3px; font-size: 11px; cursor: pointer; }
</style>
