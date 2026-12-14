<script lang="ts">
  import { divergingRGB } from "../lib/colormap";
  let { scale, note = "", label = "n − n_amb" }: { scale: number; note?: string; label?: string } = $props();
  const stops = Array.from({ length: 11 }, (_, i) => -1 + i / 5);
  const gradient = stops.map((t) => `rgb(${divergingRGB(t).join(",")})`).join(",");
</script>

<div class="cb">
  <span>{(-scale).toExponential(2)}</span>
  <div class="bar" style={`background: linear-gradient(to right, ${gradient})`}></div>
  <span>+{scale.toExponential(2)}</span>
  <em data-testid="colorbar-label">{label}{note ? ` · ${note}` : ""}</em>
</div>

<style>
  .cb { display: flex; align-items: center; gap: 6px; font-size: 11px; }
  .bar { width: 140px; height: 10px; border-radius: 2px; }
  em { color: var(--muted); font-style: normal; }
</style>
