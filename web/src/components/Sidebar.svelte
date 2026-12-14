<script lang="ts">
  import type { ComponentSpec, EosEntry, Material, Selection, Spec } from "../lib/types";
  import AmbientEditor from "./AmbientEditor.svelte";
  import ComponentEditor from "./ComponentEditor.svelte";
  import DetectorEditor from "./DetectorEditor.svelte";
  import OptionsEditor from "./OptionsEditor.svelte";
  import { componentsWithErrors } from "../lib/scene";
  import ProfileReference, { type Profile } from "./ProfileReference.svelte";
  import SourceEditor from "./SourceEditor.svelte";
  import StopEditor from "./StopEditor.svelte";
  import type { StopCheck } from "../lib/imaging";
  import { atRest, differs, setAtRest } from "../lib/reference";

  let { spec, selection, materials, eos, errors, warnings, nAmbient, sceneWarnings, checks, onchange, onselect, onadd, onaddstop }:
    { spec: Spec; selection: Selection; materials: Material[]; eos: EosEntry[]; errors: Record<string, string>;
      warnings: Record<string, string>; nAmbient: number | null; sceneWarnings: string[]; checks: StopCheck[];
      onchange: (s: Spec) => void;
      onselect: (s: Selection) => void; onadd: () => void; onaddstop: () => void } = $props();

  let restView = $state(false);
  $effect(() => { void selection; restView = false; });
  const edit = (f: (s: Spec) => void) => { const s = structuredClone($state.snapshot(spec)) as Spec; f(s); onchange(s); };
  const errored = $derived(componentsWithErrors(errors));
  const unmatched = $derived(Object.entries(errors).filter(([p]) => !/^(components\[\d+\]|stops\[\d+\]|ambient|source\.)/.test(p)));
  const stopErr = $derived(new Set(Object.keys(errors).map((p) => /^stops\[(\d+)\]/.exec(p)?.[1]).filter((v) => v !== undefined).map(Number)));
  const sourceErr = $derived(Object.keys(errors).some((p) => p.startsWith("source.")));

  function useProfile(p: Profile) {
    if (selection.kind !== "component") return;
    const i = selection.index;
    const rest = restView && spec.components[i].under_test && spec.components[i].reference !== null;
    edit((s) => {
      const loaded: ComponentSpec = s.components[i];
      const c: ComponentSpec = rest ? atRest(loaded) : loaded;  // the state on screen
      if (p.mode === "index") { c.mode = "index"; c.n = p.text; c.file = ""; }
      else {
        const fill = materials.find((m) => m.key === (p.material ?? "air"))?.fill ?? {};
        c.mode = "species";
        c.species = [{ label: p.material ?? "air", rho_valid: [], rho_source: "", K: "", K_valid: [],
                       K_source: "", K_assumes_rho: "", ...fill, rho: p.text, rho_file: "" }];
      }
      if (rest) s.components[i] = setAtRest(loaded, c);
    });
  }
</script>

<aside>
  <div class="list">
    {#each spec.components as c, i}
      <button class:on={selection.kind === "component" && selection.index === i} class:err={errored.has(i)}
        title={errored.has(i) ? "this component has an error" : ""}
        onclick={() => onselect({ kind: "component", index: i })}>{errored.has(i) ? "⚠ " : ""}{c.under_test ? (c.reference !== null ? "◎＊ " : "◎ ") : ""}{c.name}</button>
    {/each}
    {#each spec.stops as st, i}
      <button class="stopbtn" class:on={selection.kind === "stop" && selection.index === i} class:err={stopErr.has(i)}
        onclick={() => onselect({ kind: "stop", index: i })}>{stopErr.has(i) ? "⚠ " : "┆ "}{st.name}</button>
    {/each}
    <button class:on={selection.kind === "source"} class:err={sourceErr} onclick={() => onselect({ kind: "source" })}>{sourceErr ? "⚠ " : ""}source</button>
    <button class:on={selection.kind === "detector"} onclick={() => onselect({ kind: "detector" })}>sensor</button>
    <button class:on={selection.kind === "ambient"} onclick={() => onselect({ kind: "ambient" })}>ambient</button>
    <button onclick={onadd} title="add a component">+ component</button>
    <button data-testid="add-stop" onclick={onaddstop} title="add a stop (aperture, knife edge, filter)">+ stop</button>
  </div>
  {#each unmatched as [p, m]}<small class="error">{p || "spec"}: {m}</small>{/each}
  {#if selection.kind === "component" && spec.components[selection.index]}
    {@const i = selection.index}
    {@const c = spec.components[i]}
    {@const set = (nc: ComponentSpec) => edit((s) => { s.components[i] = nc; })}
    {#if c.under_test}
      <div class="state">
        <button data-testid="state-loaded" class:on={!restView} onclick={() => (restView = false)}>Loaded</button>
        <button data-testid="state-at-rest" class:on={restView} disabled={c.reference === null}
          onclick={() => (restView = true)}>At rest</button>
      </div>
      {#if c.reference === null}
        <small class="muted">Left out of the reference trace.
          <button data-testid="reference-add" onclick={() => set({ ...c, reference: {} })}>Give it an at-rest state</button></small>
      {:else}
        <small data-testid="reference-summary" class="muted">at rest: {differs(c).length ? differs(c).join(", ") : "same as loaded"}
          <button data-testid="reference-leave-out" onclick={() => { restView = false; set({ ...c, reference: null }); }}>Leave out of the reference</button></small>
      {/if}
    {/if}
    {#if c.under_test && restView && c.reference !== null}
      <ComponentEditor c={atRest(c)} index={i} at={`components[${i}].reference`} restMode {materials} {eos} {errors} {warnings}
        ambient={spec.ambient} lamRef={spec.wavelengths[0]?.lam ?? 550e-9}
        onchange={(e) => set(setAtRest(c, e))} onremove={() => {}} />
    {:else}
      <ComponentEditor {c} index={i} at={`components[${i}]`} {materials} {eos} {errors} {warnings}
        ambient={spec.ambient} lamRef={spec.wavelengths[0]?.lam ?? 550e-9}
        onchange={set}
        onremove={() => { edit((s) => { s.components.splice(i, 1); }); onselect({ kind: "ambient" }); }} />
    {/if}
    <ProfileReference onuse={useProfile} />
  {:else if selection.kind === "source"}
    <SourceEditor s={spec.source} {errors} onchange={(src) => edit((s) => { s.source = src; })} />
  {:else if selection.kind === "detector"}
    <DetectorEditor d={spec.detector} onchange={(d) => edit((s) => { s.detector = d; })} />
  {:else if selection.kind === "stop" && spec.stops[selection.index]}
    {@const i = selection.index}
    <StopEditor s={spec.stops[i]} index={i} {errors} check={checks[i] ?? null}
      onchange={(st) => edit((s) => { s.stops[i] = st; })}
      onremove={() => { edit((s) => { s.stops.splice(i, 1); }); onselect({ kind: "ambient" }); }} />
  {:else if selection.kind === "options"}
    <OptionsEditor {spec} onchange={(s) => onchange(s)} />
  {:else}
    <AmbientEditor a={spec.ambient} {materials} {eos} {errors} {warnings} {nAmbient} onchange={(a) => edit((s) => { s.ambient = a; })} />
  {/if}
  {#if sceneWarnings.length}
    <details class="warn"><summary>{sceneWarnings.length} warning(s)</summary>
      {#each sceneWarnings as w}<p>{w}</p>{/each}</details>
  {/if}
</aside>

<style>
  aside { width: 270px; flex: none; overflow-y: auto; padding: 8px; background: var(--panel);
    border-right: 1px solid var(--line); display: flex; flex-direction: column; gap: 8px; }
  .list { display: flex; flex-wrap: wrap; gap: 3px; }
  .list button { font-size: 12px; padding: 1px 6px; }
  .list .on { border-color: var(--accent); color: var(--accent); }
  .list .err { border-color: var(--error); color: var(--error); }
  .warn { color: var(--warn); font-size: 12px; }
  .state { display: flex; gap: 4px; }
  .state .on { border-color: var(--accent); color: var(--accent); }
  .muted { font-size: 12px; }
</style>
