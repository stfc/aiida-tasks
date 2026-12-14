// Structure and trajectory fixtures for the matterviz viewer, in matterviz's pymatgen-style JSON.
//   podman run --rm -v $PWD/viewers/fixtures:/fix node:24-bookworm-slim node /fix/gen_structure.mjs
// Deterministic: seeded PRNG, no external data.
import { writeFileSync } from 'node:fs';

const A = 5.64; // rock-salt NaCl conventional cell, Angstrom
const N = 2; // 2x2x2 supercell -> 64 atoms
const BASIS = [
  ['Na', [0, 0, 0]], ['Na', [0, 0.5, 0.5]], ['Na', [0.5, 0, 0.5]], ['Na', [0.5, 0.5, 0]],
  ['Cl', [0.5, 0.5, 0.5]], ['Cl', [0.5, 0, 0]], ['Cl', [0, 0.5, 0]], ['Cl', [0, 0, 0.5]],
];
const r5 = (x) => Math.round(x * 1e5) / 1e5;

function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rng = mulberry32(42);
const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());

const lattice = { matrix: [[A * N, 0, 0], [0, A * N, 0], [0, 0, A * N]], pbc: [true, true, true] };
const base = [];
for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) for (let k = 0; k < N; k++)
  for (const [el, [x, y, z]] of BASIS) base.push([el, [(x + i) / N, (y + j) / N, (z + k) / N]]);

const site = (el, abc) => ({ species: [{ element: el, occu: 1 }], abc: abc.map(r5) });
const structure = (disp) => ({
  lattice,
  sites: base.map(([el, abc], idx) => site(el, abc.map((c, a) => c + (disp ? disp[idx][a] / (A * N) : 0)))),
});

writeFileSync(new URL('structure_64.json', import.meta.url), JSON.stringify(structure(null)));

const FRAMES = 100;
const K = 3.2; // eV/A^2 harmonic spring, toy model
const frames = [];
for (let f = 0; f < FRAMES; f++) {
  const amp = 0.04 + 0.10 * Math.min(1, f / 40); // thermal amplitude, Angstrom
  const disp = base.map(() => [gauss() * amp, gauss() * amp, gauss() * amp]);
  let e = 0, fmax = 0;
  for (const d of disp) {
    const u2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
    e += 0.5 * K * u2;
    fmax = Math.max(fmax, K * Math.sqrt(u2));
  }
  const temperature = 300 * (amp / 0.14) ** 2;
  frames.push({
    structure: structure(disp), step: f * 10,
    metadata: { energy: r5(-3.2 * 64 + e), temperature: r5(temperature), force_max: r5(fmax) },
  });
}
writeFileSync(new URL('trajectory_100.json', import.meta.url), JSON.stringify({ frames, metadata: { source: 'poc toy harmonic model' } }));
console.log('ok', base.length, 'atoms', FRAMES, 'frames');
