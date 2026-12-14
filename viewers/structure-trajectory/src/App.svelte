<script>
  import { Structure } from 'matterviz/structure'
  import { Trajectory } from 'matterviz/trajectory'
  import { getView } from './state.svelte.js'
  import { poc, mark } from '../../shared/poc.js'

  let view = $derived(getView())
  let fps = $state(30)
  let step = $state(0)
  let display_mode = $state('auto')

  poc.set_fps = (value) => (fps = value)
  poc.set_display_mode = (value) => (display_mode = value)
  poc.steps = 0
  poc.step_log = []

  const on_step_change = (data) => {
    poc.steps++
    step = data.step_idx ?? step
  }
  const on_controller = (controller) => (poc.controller = controller)
  const on_rendered = () => mark('scene_submitted')
</script>

{#if view.kind === 'structure'}
  <Structure
    structure={view.structure}
    analyze_symmetry={false}
    {on_rendered}
    render_token={1}
    style="height: 560px"
  />
{:else if view.kind === 'trajectory'}
  <Trajectory
    trajectory={view.run}
    bind:fps
    bind:display_mode
    {on_step_change}
    {on_controller}
    structure_props={{ analyze_symmetry: false }}
    style="height: 640px"
  />
{/if}
