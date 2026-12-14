"""Oracle for the Bloch phase: does the displacement pattern matterviz builds satisfy the
supercell equation of motion  Phi c = m w^2 c  with the force constants that produced the fixture?

Input: the pattern the page exposes (test/out/phonon_pattern_*.json, written by sp.test.cjs) for a
non-Gamma q-point commensurate with the 3x3x3 supercell. The check is done against the toy
force field in gen_phonon.py (independent of matterviz and of the eigenvectors in the fixture).
Also checks the alternative convention (phase of the lattice vector R only, without the basis
position) to show which convention matterviz and phonopy agree on.

    podman run --rm -v $PWD/viewers/fixtures:/fix -v $PWD/viewers/test/out:/out \
        aiida-tasks-dev:exp-compare python /fix/verify_phonon.py /out/phonon_pattern_lean.json
"""

import json
import sys

import numpy as np

sys.path.insert(0, "/fix")
from gen_phonon import A, LATTICE, MASSES, SCALED, VASP_TO_THZ, toy_force_constants  # noqa: E402

pattern = json.load(open(sys.argv[1]))
scaling = np.array(pattern["scaling"])
tau = np.array(SCALED)
atom_idx = np.array(pattern["atom_idx"])
cell_pos = np.array(pattern["cell_position"]).reshape(-1, 3)
disp = np.array(pattern["displacements"]).reshape(-1, 3, 2)  # (site, axis, re/im)
c_all = disp[..., 0] + 1j * disp[..., 1]
q = np.array(pattern["q_position"])
freq = pattern["frequency"]

R = np.rint(cell_pos - tau[atom_idx]).astype(int)
assert np.allclose(cell_pos - tau[atom_idx], R, atol=1e-6), "cell_position is not R + tau"
base = np.all((R >= 0) & (R < scaling), axis=1)
idx = np.flatnonzero(base)
assert len(idx) == 54, len(idx)

# periodic images (R = 3) must carry the same displacement as the base site (q commensurate)
image_dev = 0.0
lookup = {(tuple(R[i] % scaling), atom_idx[i]): i for i in idx}
for i in np.flatnonzero(~base):
    j = lookup[(tuple(R[i] % scaling), atom_idx[i])]
    image_dev = max(image_dev, float(np.abs(c_all[i] - c_all[j]).max()))

sc_cell = LATTICE * scaling[:, None]
pos = (cell_pos[idx]) @ LATTICE
masses = np.array(MASSES)[atom_idx[idx]]
fc = toy_force_constants(pos, sc_cell)
lam = (freq / VASP_TO_THZ) ** 2


def residual(c):
    c = c[idx].reshape(-1)
    n = len(idx)
    f = np.einsum("ijab,jb->ia", fc, c.reshape(n, 3)).reshape(-1)
    target = (masses[:, None] * lam * c.reshape(n, 3)).reshape(-1)
    return float(np.linalg.norm(f - target) / np.linalg.norm(f))


with_tau = residual(c_all)

# the same pattern re-built without the basis-position phase: u = e/sqrt(m) exp(2 pi i q.R)
phase_matterviz = np.exp(2j * np.pi * (cell_pos @ q))
phase_R_only = np.exp(2j * np.pi * (R @ q))
c_R_only = c_all * (phase_R_only / phase_matterviz)[:, None]
without_tau = residual(c_R_only)

out = {
    "q": q.tolist(), "frequency_thz": freq, "sites_checked": int(len(idx)),
    "residual_matterviz_phase_R_plus_tau": with_tau,
    "residual_phase_R_only": without_tau,
    "image_atom_max_deviation": image_dev,
    "matterviz_pattern_is_eigenvector": with_tau < 1e-4,
}
print(json.dumps(out, indent=2))
json.dump(out, open("/out/phonon_oracle.json", "w"), indent=2)
