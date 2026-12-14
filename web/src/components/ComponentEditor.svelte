<script lang="ts">
  import { dispersesLike } from "../lib/api";
  import { setUnderTest } from "../lib/reference";
  import { pressureProfiles, temperatureProfiles, type FieldProfile } from "../lib/thermo";
  import type { AmbientSpec, ComponentSpec, EosEntry, Material, Species } from "../lib/types";
  import ExprField from "./ExprField.svelte";
  import NumberField from "./NumberField.svelte";
  import RangeChips from "./RangeChips.svelte";
  import SpeciesEditor from "./SpeciesEditor.svelte";
  let { c, index, at, restMode = false, materials, eos, errors, warnings, ambient, lamRef, onchange, onremove }:
    { c: ComponentSpec; index: number; at: string; restMode?: boolean; materials: Material[]; eos: EosEntry[]; errors: Record<string, string>;
      warnings: Record<string, string>; ambient: AmbientSpec; lamRef: number; onchange: (c: ComponentSpec) => void; onremove: () => void } = $props();
  let dispError = $state("");
  async function disperse(key: string) {
    const r = await dispersesLike(key, lamRef, 293.15);
    if (!r.ok) { dispError = r.errors[0]?.message ?? "failed"; return; }
    dispError = "";
    const keep = c.n_valid.filter((x) => x.var !== "lam");
    onchange({ ...c, n: `${c.n} + ${r.data.term}`, n_valid: [...keep, ...r.data.n_valid],
               n_source: [c.n_source, r.data.n_source].filter(Boolean).join("; ") });
  }
  const tProfiles = $derived(temperatureProfiles(c.size, Number(ambient.T) || 293.15));
  const pProfiles = $derived(pressureProfiles(c.size, Number(ambient.p) || 101325));
  function pick(e: Event, list: FieldProfile[], key: "T" | "p") {
    const el = e.target as HTMLSelectElement;
    const f = list[Number(el.value)];
    el.value = "";
    if (f) onchange({ ...c, [key]: f.text, [`${key}_file`]: "" });
  }
  const axes = ["x", "y", "z"] as const;
  function setVec(key: "center" | "size", i: number, v: number) {
    const vec = [...c[key]] as [number, number, number];
    vec[i] = v;
    onchange({ ...c, [key]: vec });
  }
  const newSpecies = $derived<Species>({
    label: "air", rho: "0", rho_file: "", rho_valid: [], rho_source: "", K: "", K_valid: [], K_source: "",
    K_assumes_rho: "", ...(materials.find((m) => m.key === "air")?.fill ?? {}),
  } as Species);
  // common shapes, with numbers taken from the current box (t = thickness along z, a = half width)
  const shapes = $derived.by(() => {
    const t = +(c.size[2]).toPrecision(4), a = +(Math.min(c.size[0], c.size[1]) / 2).toPrecision(4);
    const R = +(Math.max(5 * a, a * 1.2)).toPrecision(3), R2 = +(2 * R).toPrecision(3);
    const cap = (r: number) => `${r} - sqrt(${r}**2 - x**2 - y**2)`;
    return [
      { title: `biconvex lens, R = ${R * 1e3} mm`, patch: { shape: "surfaces", front: `-${t / 2} + ${cap(R)}`, back: `${t / 2} - (${cap(R)})` } },
      { title: `plano-convex lens, R = ${R * 1e3} mm`, patch: { shape: "surfaces", front: `-${t / 2} + ${cap(R)}`, back: `${t / 2}` } },
      { title: `meniscus, R = ${R * 1e3} / ${R2 * 1e3} mm`, patch: { shape: "surfaces", front: `-${t / 2} + ${cap(R)}`, back: `${t / 2} + ${cap(R2)}` } },
      { title: "wedge (thinner towards +x)", patch: { shape: "surfaces", front: `-${t / 2}`, back: `${t / 2} - ${+(t / (4 * a)).toPrecision(3)}*x` } },
      { title: "sphere", patch: { shape: "region", region: `${+(0.45 * Math.min(...c.size)).toPrecision(3)}**2 - x**2 - y**2 - z**2` } },
      { title: "cylinder along z", patch: { shape: "region", region: `${+(0.9 * a).toPrecision(3)}**2 - x**2 - y**2` } },
    ] as { title: string; patch: Partial<ComponentSpec> }[];
  });
</script>

<div class="ed">
  {#if !restMode}
    <input class="name" value={c.name} onchange={(e) => onchange({ ...c, name: (e.target as HTMLInputElement).value })} />
  {/if}
  {#if errors[at]}<small class="error">{errors[at]}</small>{/if}
  {#if !restMode}
    <label class="ut" title="The reference trace compares the scene with this component at rest, or without it. The sensor view compares the two.">
      <input data-testid="under-test" type="checkbox" checked={c.under_test}
        onchange={(e) => onchange(setUnderTest(c, (e.target as HTMLInputElement).checked))} />
      object under test (compared with its at-rest state, or left out of the reference trace)
    </label>
  {/if}
  <div class="grid">
    {#each axes as a, i}
      <NumberField label={`centre ${a}`} value={c.center[i]} testid={`field-center-${a}`} onchange={(v) => setVec("center", i, v)} />
    {/each}
    {#each axes as a, i}
      <NumberField label={`size ${a}`} value={c.size[i]} onchange={(v) => setVec("size", i, v)} />
    {/each}
    <NumberField label="face ramp" value={c.ramp} onchange={(v) => onchange({ ...c, ramp: v })} />
    <small class="muted">{c.surface === "sharp"
      ? "Face ramp: with sharp surfaces n does not blend; the ramp is the step limit near the surfaces, so a feature thinner than ramp/5 can be stepped over."
      : "Face ramp: the thickness over which n blends smoothly from the inside value to the ambient value at the faces and surfaces; a short ramp acts like a real glass surface (check (a) warns when it is too short for rays)."}</small>
  </div>
  <div class="row">
    <label>shape <select data-testid="shape" value={c.shape} onchange={(e) => onchange({ ...c, shape: (e.target as HTMLSelectElement).value as ComponentSpec["shape"] })}>
      <option value="box">box</option><option value="surfaces">front / back surfaces</option><option value="region">region g &gt; 0</option></select></label>
    <label>surface <select data-testid="surface" value={c.surface} onchange={(e) => onchange({ ...c, surface: (e.target as HTMLSelectElement).value as ComponentSpec["surface"] })}>
      <option value="smooth">smooth</option><option value="sharp">sharp</option></select></label>
  </div>
  {#if c.shape === "surfaces"}
    <ExprField label="front surface z = f(x, y) (m, from the box centre)" value={c.front} error={errors[`${at}.front`]} onchange={(v) => onchange({ ...c, front: v })} />
    <ExprField label="back surface z = f(x, y)" value={c.back} error={errors[`${at}.back`]} onchange={(v) => onchange({ ...c, back: v })} />
  {:else if c.shape === "region"}
    <ExprField label="inside where g(x, y, z) > 0" value={c.region} error={errors[`${at}.region`]} onchange={(v) => onchange({ ...c, region: v })} />
  {/if}
  {#if errors[`${at}.shape`]}<small class="error">{errors[`${at}.shape`]}</small>{/if}
  {#if errors[`${at}.surface`]}<small class="error">{errors[`${at}.surface`]}</small>{/if}
  <small class="muted">{c.surface === "sharp"
    ? "Sharp: n jumps at the surface and rays refract by Snell's law (total internal reflection included). The face ramp is then the thinnest feature the tracer is sure not to step over."
    : "Smooth: n ramps to ambient over the face-ramp width at the box faces and the surfaces."}</small>
  <details class="shapes"><summary>Common shapes</summary>
    {#each shapes as sh}
      <div class="shape"><span>{sh.title}</span><button onclick={() => onchange({ ...c, ...sh.patch })}>use</button></div>
    {/each}
  </details>
  <ExprField label="T(x, y, z) K" value={c.T} error={errors[`${at}.T`] ?? errors[`${at}.T_file`]}
    onchange={(v) => onchange({ ...c, T: v })} />
  <select data-testid="T-profile" value="" title="fill T(x, y, z) with a common profile" onchange={(e) => pick(e, tProfiles, "T")}>
    <option value="" disabled>T profile…</option>
    {#each tProfiles as f, k}<option value={k} title={f.note}>{f.title}</option>{/each}
  </select>
  {#if warnings[`${at}.T`]}<small class="warn" data-testid="field-warning">{warnings[`${at}.T`]}</small>{/if}
  <ExprField label="p(x, y, z) Pa" value={c.p} error={errors[`${at}.p`] ?? errors[`${at}.p_file`]}
    onchange={(v) => onchange({ ...c, p: v })} />
  <select data-testid="p-profile" value="" title="fill p(x, y, z) with a common profile" onchange={(e) => pick(e, pProfiles, "p")}>
    <option value="" disabled>p profile…</option>
    {#each pProfiles as f, k}<option value={k} title={f.note}>{f.title}</option>{/each}
  </select>
  {#if warnings[`${at}.p`]}<small class="warn" data-testid="field-warning">{warnings[`${at}.p`]}</small>{/if}
  <div class="mode">
    <label><input type="radio" checked={c.mode === "species"} onchange={() => onchange({ ...c, mode: "species" })} /> matter (ρ, K)</label>
    <label><input type="radio" checked={c.mode === "index"} onchange={() => onchange({ ...c, mode: "index" })} /> index n directly</label>
  </div>
  {#if c.mode === "species"}
    {#each c.species as sp, j}
      <SpeciesEditor {sp} {materials} {eos} {errors} {warnings} path={`${at}.species[${j}]`}
        onchange={(s) => onchange({ ...c, species: c.species.map((o, k) => (k === j ? s : o)) })}
        onremove={c.species.length > 1 ? () => onchange({ ...c, species: c.species.filter((_, k) => k !== j) }) : undefined} />
    {/each}
    <button onclick={() => onchange({ ...c, species: [...c.species, { ...newSpecies }] })}>+ species</button>
    <small class="muted">n = √((1+2L)/(1−L)), L = Σ Kᵢρᵢ · x, y, z in m from the box centre</small>
  {:else if c.file}
    <small>index from file <code>{c.file}</code></small>
    {#if errors[`${at}.file`]}<small class="error">{errors[`${at}.file`]}</small>{/if}
  {:else}
    <ExprField label="n(x, y, z, lam, T, p) — x, y, z in metres from the box centre" value={c.n} error={errors[`${at}.n`]} onchange={(v) => onchange({ ...c, n: v })} />
  {/if}
  {#if c.mode === "index"}
    <RangeChips ranges={c.n_valid} source={c.n_source} error={errors[`${at}.n_valid`]} warning={warnings[`${at}.n_valid`]}
      onchange={(r) => onchange({ ...c, n_valid: r })} />
    <input class="source" placeholder="source of n" value={c.n_source}
      onchange={(e) => onchange({ ...c, n_source: (e.target as HTMLInputElement).value })} />
    <select data-testid="disperses-like" value="" title="add a material's change of n with λ (relative to the first line)"
      onchange={(e) => { const k = (e.target as HTMLSelectElement).value; (e.target as HTMLSelectElement).value = ""; if (k) disperse(k); }}>
      <option value="" disabled>Disperses like…</option>
      {#each materials as m}<option value={m.key}>{m.name}</option>{/each}
    </select>
    {#if dispError}<small class="error">{dispError}</small>{/if}
  {/if}
  {#if !restMode}<button class="danger" onclick={onremove}>delete component</button>{/if}
</div>

<style>
  .ed { display: flex; flex-direction: column; gap: 6px; }
  .name { font-weight: 600; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; font-size: 12px; }
  .shape { display: flex; justify-content: space-between; margin: 3px 0; font-size: 12px; }
  .ut { display: flex; gap: 4px; align-items: center; font-size: 12px; }
  .grid { display: flex; flex-direction: column; gap: 2px; }
  .mode { display: flex; gap: 10px; }
  .danger { color: var(--error); }
  .source { font-size: 11px; }
  .warn { color: var(--warn); font-size: 12px; }
</style>
