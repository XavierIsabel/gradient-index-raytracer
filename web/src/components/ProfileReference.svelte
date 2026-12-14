<script lang="ts">
  export interface Profile { title: string; mode: "species" | "index"; text: string; note: string; material?: string }
  let { onuse }: { onuse: (p: Profile) => void } = $props();
  const profiles: Profile[] = [
    { title: "Gaussian density bump", mode: "species", material: "air",
      text: "1.225*(1 + 0.2*exp(-(x**2 + y**2 + z**2)/(2*0.002**2)))", note: "20 % denser air, σ = 2 mm" },
    { title: "Hot plume (ideal gas)", mode: "species", material: "air",
      text: "101325*0.029/(8.314*(300 + 300*exp(-(x**2 + y**2 + z**2)/(2*0.01**2))))",
      note: "ρ = pM/(RT), T peaks at 600 K, σ = 10 mm" },
    { title: "Linear gradient (mirage)", mode: "species", material: "air",
      text: "1.225*(1 + 2*x)", note: "density rises 0.2 % per mm along x" },
    { title: "Helium jet: helium part", mode: "species", material: "he",
      text: "0.1786*exp(-(x**2 + y**2)/(2*0.002**2))", note: "add an air species 1.225*(1 - exp(...)) for the rest" },
    { title: "Parabolic GRIN rod", mode: "index",
      text: "1.5*(1 - 25.8**2*(x**2 + y**2)/2)", note: "n₀ = 1.5, g = 25.8 /m: f ≈ 50 mm for a 20 mm long rod (n_amb/f = n₀ g sin gL)" },
    { title: "Uniform glass block", mode: "index", text: "1.5", note: "faces ramp to ambient over the face-ramp width" },
  ];
</script>

<details class="ref">
  <summary>Common profiles</summary>
  {#each profiles as p}
    <div class="p">
      <div class="head"><strong>{p.title}</strong><button onclick={() => onuse(p)}>use</button></div>
      <code>{p.text}</code>
      <small class="muted">{p.mode === "species" ? `ρ (kg/m³), ${p.material}` : "n directly"} · {p.note}</small>
    </div>
  {/each}
</details>

<style>
  .ref { border-top: 1px solid var(--line); padding-top: 6px; }
  .p { display: flex; flex-direction: column; gap: 2px; margin: 6px 0; }
  .head { display: flex; justify-content: space-between; }
  code { font-size: 11px; word-break: break-all; }
</style>
