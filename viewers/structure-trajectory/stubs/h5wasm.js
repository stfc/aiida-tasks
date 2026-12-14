// No-op stand-in for h5wasm (HDF5 trajectories are parsed server-side in this design).
export const ready = Promise.reject(new Error('h5wasm is not available in this build'));
ready.catch(() => {});
export default { ready };
