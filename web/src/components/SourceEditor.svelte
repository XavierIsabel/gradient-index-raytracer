<script lang="ts">
  import type { SourceSpec } from "../lib/types";
  import NumberField from "./NumberField.svelte";
  let { s, errors = {}, onchange }:
    { s: SourceSpec; errors?: Record<string, string>; onchange: (s: SourceSpec) => void } = $props();
  const axes = ["x", "y", "z"] as const;
  const set = (patch: Partial<SourceSpec>) => onchange({ ...s, ...patch });
  function setVec(key: "center" | "direction", i: number, v: number) {
    const vec = [...s[key]] as [number, number, number]; vec[i] = v; set({ [key]: vec });
  }
</script>

<div class="ed">
  <strong>Light source</strong>
  <select value={s.kind} onchange={(e) => set({ kind: (e.target as HTMLSelectElement).value as SourceSpec["kind"] })}>
    <option value="collimated">collimated beam</option><option value="point">point source</option>
    <option value="background">textured background</option>
  </select>
  {#each axes as a, i}<NumberField label={`centre ${a}`} value={s.center[i]} onchange={(v) => setVec("center", i, v)} />{/each}
  {#each axes as a, i}<NumberField label={`dir ${a}`} value={s.direction[i]} scale={1} unit="" onchange={(v) => setVec("direction", i, v)} />{/each}
  {#if s.kind !== "point"}
    <NumberField label="width (x)" value={s.width} testid="source-width" onchange={(v) => set({ width: v })} />
    {#if errors["source.width"]}<small class="error">{errors["source.width"]}</small>{/if}
    <NumberField label="height (y)" value={s.height} testid="source-height" onchange={(v) => set({ height: v })} />
    {#if errors["source.height"]}<small class="error">{errors["source.height"]}</small>{/if}
    <NumberField label={s.kind === "background" ? "dots in x" : "rays in x"} value={s.n_u} scale={1} unit="" step="1" onchange={(v) => set({ n_u: Math.round(v) })} />
    <NumberField label={s.kind === "background" ? "dots in y" : "rays in y"} value={s.n_v} scale={1} unit="" step="1" onchange={(v) => set({ n_v: Math.round(v) })} />
    <small class="muted">x and y are the source plane's own axes (u, v in the code); they are the scene's x and y when the source faces +z.</small>
  {/if}
  {#if s.kind === "point"}
    <NumberField label="half angle" value={s.half_angle} scale={1} unit="rad" onchange={(v) => set({ half_angle: v })} />
    <NumberField label="rays/axis" value={s.n_angle} scale={1} unit="" step="1" onchange={(v) => set({ n_angle: Math.round(v) })} />
  {:else if s.kind === "background"}
    <NumberField label="cone half-angle" value={s.cone_half_angle} scale={1} unit="rad" onchange={(v) => set({ cone_half_angle: v })} />
    <NumberField label="rays per cone" value={s.n_cone} scale={1} unit="/axis" step="1" onchange={(v) => set({ n_cone: Math.round(v) })} />
    <NumberField label="dark fraction" value={s.dot_fraction} scale={1} unit="" onchange={(v) => set({ dot_fraction: v })} />
    <small class="muted">A textured screen (as in background-oriented schlieren): a grid of dots, of which a random fraction is dark and emits nothing. Every bright dot sends a cone of rays: an n × n grid of directions within the half-angle, trimmed to a circle{s.aim_point ? `, aimed at (${s.aim_point.map((v) => (v * 1e3).toFixed(1)).join(", ")}) mm` : ", along the direction"}.</small>
  {/if}
</div>

<style>.ed { display: flex; flex-direction: column; gap: 3px; }</style>
