<script lang="ts">
  let { label, value, error = "", onchange }:
    { label: string; value: string; error?: string; onchange: (v: string) => void } = $props();
  let text = $state("");
  let timer: ReturnType<typeof setTimeout> | undefined;
  $effect(() => { text = value; });
  function typed() {
    clearTimeout(timer);
    timer = setTimeout(() => { if (text !== value) onchange(text); }, 300);
  }
</script>

<label class="ef">
  <span>{label}</span>
  <textarea rows="2" spellcheck="false" bind:value={text} oninput={typed} class:bad={!!error}></textarea>
  {#if error}<small class="error">{error}</small>{/if}
</label>

<style>
  .ef { display: flex; flex-direction: column; gap: 2px; }
  textarea { font-family: ui-monospace, monospace; font-size: 12px; resize: vertical; }
  .bad { border-color: var(--error); }
</style>
