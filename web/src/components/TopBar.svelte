<script lang="ts">
  import type { PresetInfo, RunResult, SavedInfo } from "../lib/types";
  let { name, presets, saved, running, run, stale, saveState, problems = [], showRays = $bindable(true), split = $bindable(0.65), onname, onpreset, onopen, onsave, onrun, onoverwrite, onoptions }:
    { name: string; presets: PresetInfo[]; saved: SavedInfo[]; running: boolean; run: RunResult | null;
      stale: boolean; saveState: string; problems?: string[]; showRays?: boolean; split?: number; onname: (n: string) => void; onpreset: (k: string) => void;
      onopen: (n: string) => void; onsave: () => void; onrun: () => void; onoverwrite: () => void;
      onoptions: () => void } = $props();
</script>

<header>
  <input class="name" value={name} onchange={(e) => onname((e.target as HTMLInputElement).value)} />
  <select data-testid="preset" value="" onchange={(e) => { const v = (e.target as HTMLSelectElement).value; if (v) onpreset(v); }}>
    <option value="">example…</option>
    {#each presets as p}<option value={p.key}>{p.name}</option>{/each}
  </select>
  <select value="" onchange={(e) => { const v = (e.target as HTMLSelectElement).value; if (v) onopen(v); }}>
    <option value="">open…</option>
    {#each saved as s}<option value={s.name}>{s.title}</option>{/each}
  </select>
  <button onclick={onsave}>save</button>
  {#if saveState === "exists"}<button class="warnbtn" onclick={onoverwrite}>overwrite?</button>
  {:else if saveState}<span class="muted">{saveState}</span>{/if}
  <span class="seg">
    <button data-testid="view-scene" title="scene only (drag the divider to share the screen)"
      class:on={split === 1} onclick={() => (split = 1)}>Scene</button><button data-testid="view-sensor"
      title="sensor only" class:on={split === 0} onclick={() => (split = 0)}>Sensor</button>
  </span>
  <button data-testid="options" title="trace settings: wavelength, checkpoint planes, check thresholds" onclick={onoptions}>⚙</button>
  <button data-testid="run" class="run" disabled={running} onclick={onrun}>{running ? "running…" : "▶ Run"}</button>
  {#if run}
    <label class="toggle"><input data-testid="show-rays" type="checkbox" bind:checked={showRays} /> rays</label>
    <span class="badge" class:ok={!problems.length} class:bad={problems.length} class:stale title={problems.join('; ') || 'all checks passed'}>
      {run.lines.reduce((a, l) => a + (l.counts.DETECTED ?? 0), 0)}/{run.n_rays * run.lines.length} on sensor{run.lines.length > 1 ? ` (${run.lines.length} lines)` : ""} · {problems.length ? `${problems.length} flag(s)` : "checks passed"} · {run.runtime.toFixed(1)} s{stale ? " · outdated" : ""}
    </span>
  {/if}
</header>

<style>
  header { display: flex; gap: 6px; align-items: center; padding: 5px 8px; background: var(--panel); border-bottom: 1px solid var(--line); }
  .name { width: 18em; font-weight: 600; }
  .run { background: #1f5130; border-color: #2f7a48; }
  .badge { padding: 2px 8px; border-radius: 10px; font-size: 12px; border: 1px solid var(--line); }
  .badge.ok { color: var(--ok); } .badge.bad { color: var(--warn); } .badge.stale { opacity: 0.6; }
  .warnbtn { color: var(--warn); }
  .seg button { border-radius: 0; }
  .seg button:first-child { border-radius: 4px 0 0 4px; }
  .seg button:last-child { border-radius: 0 4px 4px 0; }
  .seg .on { border-color: var(--accent); color: var(--accent); }
  .toggle { display: flex; gap: 3px; align-items: center; font-size: 12px; }
</style>
