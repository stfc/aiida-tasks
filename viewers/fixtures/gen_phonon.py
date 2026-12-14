"""Phonon fixture: phonopy band-structure eigenvectors of a toy rock-salt crystal, as matterviz
`PhononModeData` JSON (docs/viewer-options.md section 6) plus a total DOS.

Run in the aiida-tasks-dev image (it ships phonopy and numpy):
    podman run --rm -v $PWD/viewers/fixtures:/fix aiida-tasks-dev:exp-compare python /fix/gen_phonon.py

The crystal is the 2-atom primitive cell of zinc-blende ZnS (a = 5.41 A, no inversion centre, so the
eigenvectors are genuinely complex) with a central-spring toy force field (nearest neighbours
Zn-S, next-nearest same-species). Frequencies are not ZnS's, but the eigenvectors are genuine
phonopy output with phonopy's phase convention.
Path: GAMMA-X-W-L-GAMMA, 31+16+16+31 q-points (94 in total, junctions repeated as phonopy does).
"""

import itertools
import json
from pathlib import Path

import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

OUT = Path(__file__).parent
A = 5.41
LATTICE = np.array([[0, A / 2, A / 2], [A / 2, 0, A / 2], [A / 2, A / 2, 0]])
SYMBOLS = ["Zn", "S"]
MASSES = [65.38, 32.06]
SCALED = [[0, 0, 0], [0.25, 0.25, 0.25]]
K_NN, K_NNN, R_NN, R_CUT = 2.5, 0.6, 3.0, 4.1  # eV/A^2, eV/A^2, A, A
VASP_TO_THZ = 15.633302  # sqrt(eV/A^2/amu) -> THz, phonopy's factor

PATH = [
    ("GAMMA", [0, 0, 0], "X", [0.5, 0, 0.5], 31),
    ("X", [0.5, 0, 0.5], "W", [0.5, 0.25, 0.75], 16),
    ("W", [0.5, 0.25, 0.75], "L", [0.5, 0.5, 0.5], 16),
    ("L", [0.5, 0.5, 0.5], "GAMMA", [0, 0, 0], 31),
]


def toy_force_constants(positions, cell):
    """Central-spring force constants (N, N, 3, 3) of a periodic supercell, acoustic sum rule exact."""
    n = len(positions)
    fc = np.zeros((n, n, 3, 3))
    shifts = [np.array(s) @ cell for s in itertools.product((-1, 0, 1), repeat=3)]
    for i in range(n):
        for j in range(n):
            for shift in shifts:
                d = positions[j] + shift - positions[i]
                r = np.linalg.norm(d)
                if r < 1e-8 or r > R_CUT:
                    continue
                k = K_NN if r < R_NN else K_NNN
                block = k * np.outer(d, d) / r**2
                fc[i, j] -= block
                fc[i, i] += block
    return fc


def build_phonopy(supercell=(3, 3, 3)):
    unit = PhonopyAtoms(symbols=SYMBOLS, cell=LATTICE, scaled_positions=SCALED, masses=MASSES)
    # primitive_matrix is explicit: phonopy 4.x otherwise picks its own primitive cell, whose
    # reciprocal basis the q-points are then expressed in (not the exported `lattice`).
    ph = Phonopy(unit, supercell_matrix=np.diag(supercell), primitive_matrix=np.eye(3))
    assert np.allclose(ph.primitive.cell, LATTICE)
    ph.force_constants = toy_force_constants(ph.supercell.positions, ph.supercell.cell)
    return ph


def main():
    ph = build_phonopy()
    segments = [
        [np.array(a) + (np.array(b) - np.array(a)) * t for t in np.linspace(0, 1, n)]
        for _, a, _, b, n in PATH
    ]
    ph.run_band_structure(segments, with_eigenvectors=True)
    band = ph.get_band_structure_dict()
    natom = len(SYMBOLS)

    qpoints, path_segments = [], []
    for seg_idx, (label0, _, label1, _, n) in enumerate(PATH):
        start = len(qpoints)
        for iq in range(n):
            freqs = band["frequencies"][seg_idx][iq]
            eig = band["eigenvectors"][seg_idx][iq]  # (3N, nbands): columns are modes
            modes = []
            for m in range(3 * natom):
                vec = eig[:, m].reshape(natom, 3)
                modes.append(
                    {
                        "frequency": round(float(freqs[m]), 6),
                        "eigenvector": [
                            [[round(float(c.real), 7), round(float(c.imag), 7)] for c in atom]
                            for atom in vec
                        ],
                    }
                )
            qpoints.append(
                {
                    "q_position": [round(float(x), 12) for x in band["qpoints"][seg_idx][iq]],
                    "distance": round(float(band["distances"][seg_idx][iq]), 10),
                    "modes": modes,
                }
            )
        path_segments.append(
            {"start_index": start, "end_index": len(qpoints) - 1, "start_label": label0, "end_label": label1}
        )

    phonon_modes = {
        "n_atoms": natom,
        "lattice": LATTICE.tolist(),
        "atoms": [
            {"symbol": s, "mass": m, "coordinates": c} for s, m, c in zip(SYMBOLS, MASSES, SCALED)
        ],
        "path_segments": path_segments,
        "qpoints": qpoints,
    }

    ph.run_mesh([24, 24, 24])
    ph.run_total_dos(sigma=0.12, freq_pitch=0.05)
    dos = ph.get_total_dos_dict()
    payload = {
        "phonon_modes": phonon_modes,
        "dos": {
            "type": "phonon",
            "frequencies": [round(float(f), 4) for f in dos["frequency_points"]],
            "densities": [round(float(d), 6) for d in dos["total_dos"]],
        },
        "meta": {"generator": "gen_phonon.py", "phonopy": __import__("phonopy").__version__, "units": "THz"},
    }
    (OUT / "phonon_modes.json").write_text(json.dumps(payload, separators=(",", ":")))
    nonzero_imag = sum(
        1 for q in qpoints for mo in q["modes"] for atom in mo["eigenvector"] for c in atom if abs(c[1]) > 1e-3
    )
    print("qpoints", len(qpoints), "bytes", (OUT / "phonon_modes.json").stat().st_size,
          "eigenvector components with |Im|>1e-3:", nonzero_imag)
    print("freq range THz", min(m["frequency"] for q in qpoints for m in q["modes"]),
          max(m["frequency"] for q in qpoints for m in q["modes"]))


if __name__ == "__main__":
    main()
