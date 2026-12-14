"""A bands-only payload as the `bands` view makes it, from empty-lattice (free electron) bands of
an fcc primitive cell on the path GAMMA-X | U-K-GAMMA-L: `bands.json`. Run in the dev image with
the repo mounted at /app (it calls `band_structure` of aiida_tasks.tasks.dft_bands_view).
Also writes `phonon_modes_nodos.json` and `phonon_modes_emptydos.json` (phonon_modes.json without
its DOS, and with an empty one) and
`trajectory_too_large*.json` (the payloads of a trajectory over the site limit)."""

import itertools
import json
from pathlib import Path

import numpy as np

from aiida_tasks.tasks.dft_bands_view import band_structure
from aiida_tasks.tasks.structure_views import TOO_LARGE_NOTICE

OUT = Path(__file__).parent
A = 5.43
CELL = np.array([[0, A / 2, A / 2], [A / 2, 0, A / 2], [A / 2, A / 2, 0]])
RECIP = np.linalg.inv(CELL).T  # without 2 pi: k-points in 1/A, fractional coordinates against RECIP
POINTS = {
    "GAMMA": [0, 0, 0],
    "X": [0.5, 0, 0.5],
    "U": [0.625, 0.25, 0.625],
    "K": [0.375, 0.375, 0.75],
    "L": [0.5, 0.5, 0.5],
}
# Two continuous paths; the jump between them is where two consecutive k-points are labelled.
PATHS = [(["GAMMA", "X"], 20), (["U", "K", "GAMMA", "L"], 14)]
EV_PER_INV_A2 = 3.81  # hbar^2 / 2m in eV A^2


def main() -> None:
    kpoints, labels = [], []
    for names, n in PATHS:
        for i, (a, b) in enumerate(zip(names, names[1:])):
            start, end = np.array(POINTS[a], dtype=float), np.array(POINTS[b], dtype=float)
            if i == 0:
                labels.append((len(kpoints), a))
            ts = np.linspace(0, 1, n)[0 if i == 0 else 1 :]
            kpoints.extend(start + (end - start) * t for t in ts)
            labels.append((len(kpoints) - 1, b))
    kpoints = np.array(kpoints)
    shifts = np.array(list(itertools.product(range(-3, 4), repeat=3)), dtype=float)
    bands = []
    for k in kpoints:
        energy = np.sum(((k + shifts) @ RECIP) ** 2, axis=1) * EV_PER_INV_A2 * 4 * np.pi**2
        bands.append(np.sort(energy)[:8])
    bands = np.array(bands) - 10.0
    structure = band_structure(kpoints, bands, labels, cell=CELL, efermi=float(bands[:, 3].max()))
    summary = {"n_kpoints": len(kpoints), "n_bands": 8, "units": "eV"}
    (OUT / "bands.json").write_text(
        json.dumps({"band_structure": structure, "summary": summary}, separators=(",", ":"))
    )

    phonon = json.loads((OUT / "phonon_modes.json").read_text())
    phonon.pop("dos", None)
    (OUT / "phonon_modes_nodos.json").write_text(json.dumps(phonon, separators=(",", ":")))
    phonon["dos"] = {"type": "phonon", "frequencies": [], "densities": []}
    (OUT / "phonon_modes_emptydos.json").write_text(json.dumps(phonon, separators=(",", ":")))

    flagged = {
        "too_large": True,
        "notice": TOO_LARGE_NOTICE,
        "download_url": None,
        "summary": {"uuid": "00000000-0000-0000-0000-000000000000", "n_frames": 5000},
    }
    (OUT / "trajectory_too_large.json").write_text(json.dumps(flagged))
    flagged["download_url"] = "https://example.invalid/raw/00000000-0000-0000-0000-000000000000"
    (OUT / "trajectory_too_large_link.json").write_text(json.dumps(flagged))
    print("bands", structure["nb_bands"], len(kpoints), [b["name"] for b in structure["branches"]])


if __name__ == "__main__":
    main()
