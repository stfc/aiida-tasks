// No-op stand-in for @spglib/moyo-wasm: symmetry analysis needs WASM, which the MCP Apps CSP
// does not allow. Structure is mounted with analyze_symmetry={false}, so none of this runs.
const off = () => { throw new Error('moyo-wasm is not available in this build'); };
export default async function init() {}
export const analyze_cell = off;
export const hall_symbol_entries_from_number = () => [];
export const wyckoff_positions = () => [];
