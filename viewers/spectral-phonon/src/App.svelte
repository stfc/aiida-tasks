<script>
  import { Bands, BandsAndDos, PhononModeExplorer } from 'matterviz/spectral'
  import { getView } from './state.svelte.js'
  import { poc } from '../../shared/poc.js'

  let view = $derived(getView())
  let selection = $state()
  let fps = $state(24)
  let n_frames = $state(48)
  let supercell = $state([3, 3, 3])
  let show_bz_inset = $state(true)

  poc.set_selection = (value) => (selection = value)
  poc.get_selection = () => $state.snapshot(selection)
  poc.set_fps = (value) => (fps = value)
  poc.set_supercell = (value) => (supercell = value)
  poc.set_bz_inset = (value) => (show_bz_inset = value)
  const on_controller = (controller) => (poc.controller = controller)
</script>

{#if view.kind}
  {#if view.dos}
    <h2>Bands and DOS</h2>
    <BandsAndDos
      band_structs={{ [view.bands.type]: view.bands }}
      doses={{ [view.bands.type]: view.dos }}
      style="height: 340px"
    />
  {:else}
    <h2>Bands</h2>
    <Bands band_structs={{ [view.bands.type]: view.bands }} style="height: 340px" />
  {/if}
  {#if view.dataset}
    <h2>Phonon mode explorer</h2>
    <PhononModeExplorer
      phonons={view.dataset}
      bind:selection
      bind:fps
      bind:n_frames
      bind:supercell
      {show_bz_inset}
      trajectory_props={{ on_controller }}
      style="height: 560px"
    />
  {/if}
{/if}

<style>
  h2 { font-size: 13px; margin: 10px 0 4px; }
</style>
