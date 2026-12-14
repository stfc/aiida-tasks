// The payload on display. Raw state: eigenvector tables are large, immutable data.
let current = $state.raw({ kind: null });
export const getView = () => current;
export const setView = (view) => { current = view; };
