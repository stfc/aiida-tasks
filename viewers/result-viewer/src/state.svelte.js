// The matterviz payload on display. Raw state: structures, trajectories and eigenvector tables
// are large, immutable data.
let current = $state.raw({ kind: null });
export const getView = () => current;
export const setView = (view) => {
  if (current.run && current.run !== view.run) current.run.dispose?.();
  current = view;
};
