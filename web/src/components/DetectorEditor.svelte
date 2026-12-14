<script lang="ts">
  import type { DetectorSpec } from "../lib/types";
  import NumberField from "./NumberField.svelte";
  let { d, onchange }: { d: DetectorSpec; onchange: (d: DetectorSpec) => void } = $props();
  const axes = ["x", "y", "z"] as const;
  function setC(i: number, v: number) { const c = [...d.center] as [number, number, number]; c[i] = v; onchange({ ...d, center: c }); }
</script>

<div class="ed">
  <strong>Sensor</strong>
  {#each axes as a, i}<NumberField label={`centre ${a}`} value={d.center[i]} onchange={(v) => setC(i, v)} />{/each}
  <NumberField label="width (x)" value={d.width} onchange={(v) => onchange({ ...d, width: v })} />
  <NumberField label="height (y)" value={d.height} onchange={(v) => onchange({ ...d, height: v })} />
  <NumberField label="pixels in x" value={d.pixels[0]} scale={1} unit="" step="1" onchange={(v) => onchange({ ...d, pixels: [Math.round(v), d.pixels[1]] })} />
  <NumberField label="pixels in y" value={d.pixels[1]} scale={1} unit="" step="1" onchange={(v) => onchange({ ...d, pixels: [d.pixels[0], Math.round(v)] })} />
  <small class="muted">x and y are the sensor's own axes (u, v in the code); they are the scene's x and y while the sensor faces +z.</small>
</div>

<style>.ed { display: flex; flex-direction: column; gap: 3px; }</style>
