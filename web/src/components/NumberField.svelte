<script lang="ts">
  let { label, value, scale = 1e3, unit = "mm", step = "any", testid = "", onchange }:
    { label: string; value: number; scale?: number; unit?: string; step?: string; testid?: string;
      onchange: (v: number) => void } = $props();
  let text = $state("");
  $effect(() => { text = String(+(value * scale).toPrecision(6)); });
  function commit() {
    const v = Number(text);
    if (Number.isFinite(v) && v / scale !== value) onchange(v / scale);
    else text = String(+(value * scale).toPrecision(6));
  }
</script>

<label class="nf">
  <span>{label}</span>
  <input data-testid={testid} type="number" {step} bind:value={text} onblur={commit}
    onkeydown={(e) => e.key === "Enter" && commit()} />
  <em>{unit}</em>
</label>

<style>
  .nf { display: grid; grid-template-columns: 5.5em 1fr 2.2em; gap: 4px; align-items: center; }
  .nf input { width: 100%; }
  em { font-style: normal; color: var(--muted); font-size: 11px; }
</style>
