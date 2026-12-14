<script>
  import { Structure } from 'matterviz/structure'
  import { Trajectory } from 'matterviz/trajectory'
  import { Bands, BandsAndDos, PhononModeExplorer } from 'matterviz/spectral'
  import { getView } from './state.svelte.js'
  import { poc, mark } from '../../shared/poc.js'

  let view = $derived(getView())
  let selection = $state()
  let traj_fps = $state(30)
  let phonon_fps = $state(24)
  let step = $state(0)
  let display_mode = $state('auto')
  let n_frames = $state(48)
  let supercell = $state([3, 3, 3])
  let show_bz_inset = $state(true)

  poc.set_selection = (value) => (selection = value)
  poc.get_selection = () => $state.snapshot(selection)
  poc.set_fps = (value) => {
    traj_fps = value
    phonon_fps = value
  }
  poc.set_display_mode = (value) => (display_mode = value)
  poc.set_supercell = (value) => (supercell = value)
  poc.set_bz_inset = (value) => (show_bz_inset = value)
  poc.steps = 0
  poc.step_log = []

  const on_step_change = (data) => {
    poc.steps++
    step = data.step_idx ?? step
  }
  const on_controller = (controller) => (poc.controller = controller)
  const on_rendered = () => mark('scene_submitted')
</script>

{#if view.kind === 'phonon' || view.kind === 'bands'}
  {#if view.dos}
    <h2>Bands and DOS</h2>
    <BandsAndDos
      band_structs={{ [view.bands.type || 'bands']: view.bands }}
      doses={{ [view.bands.type || 'bands']: view.dos }}
      style="height: 340px"
    />
  {:else}
    <h2>Bands</h2>
    <Bands
      band_structs={{ [view.bands.type || 'bands']: view.bands }}
      style="height: 340px"
    />
  {/if}
  {#if view.dataset}
    <h2>Phonon mode explorer</h2>
    <PhononModeExplorer
      phonons={view.dataset}
      bind:selection
      bind:fps={phonon_fps}
      bind:n_frames
      bind:supercell
      {show_bz_inset}
      trajectory_props={{ on_controller }}
      style="height: 560px"
    />
  {/if}
{:else if view.kind === 'trajectory'}
  <Trajectory
    trajectory={view.run}
    bind:fps={traj_fps}
    bind:display_mode
    {on_step_change}
    {on_controller}
    structure_props={{ analyze_symmetry: false }}
    style="height: 640px"
  />
{:else if view.kind === 'structure'}
  <Structure
    structure={view.structure}
    analyze_symmetry={false}
    {on_rendered}
    render_token={1}
    style="height: 560px"
  />
{/if}

<style>
  h2 { font-size: 13px; margin: 10px 0 4px; }
</style>
