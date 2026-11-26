"""Database fixtures shared by the task tests: an SSSP pseudo family, a BCC-Fe trajectory, and
synthetic EXAFS ensemble archives and experimental spectra."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
from aiida import orm
from aiida_feff.data.archive import ExafsArchiveData
from aiida_pseudo.data.pseudo import UpfData
from aiida_pseudo.groups.family import SsspFamily
from md_exafs import EnsembleWriter, average_chi_arrays

from aiida_tasks.tasks.qe_common import PSEUDO_FAMILY

UPF = """<UPF version="2.0.1">
  <PP_HEADER
    element="{element}"
    z_valence="{z_valence}"
    core_correction="F"
  />
</UPF>
"""
CUTOFFS_RY = {"cutoff_wfc": 45.0, "cutoff_rho": 360.0}
BCC_A = 2.87


def sssp_family(elements: dict[str, float]) -> SsspFamily:
    """A stored SSSP-labelled family with one pseudo per element and cutoffs in Ry."""
    family = SsspFamily(label=PSEUDO_FAMILY).store()
    pseudos = []
    for element, z_valence in elements.items():
        content = UPF.format(element=element, z_valence=z_valence).encode()
        pseudos.append(UpfData(io.BytesIO(content), filename=f"{element}.upf").store())
    family.add_nodes(pseudos)
    family.set_cutoffs(
        {el: dict(CUTOFFS_RY) for el in elements}, stringency="efficiency", unit="Ry"
    )
    return family


def bcc_trajectory(reps: int = 3, n_frames: int = 3, steps=None, cells=None, store=True):
    """A BCC-Fe trajectory of ``reps``^3 cells with step numbers 0, 10, 20, ...

    Stored by default; pass ``store=False`` to edit its arrays before storing it yourself.
    """
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    offsets = np.array([[i, j, k] for i in range(reps) for j in range(reps) for k in range(reps)])
    frac = (offsets[:, None, :] + basis[None]).reshape(-1, 3)
    eq = frac * BCC_A
    cell = np.eye(3) * BCC_A * reps
    rng = np.random.default_rng(0)
    positions = eq[None] + rng.normal(scale=0.05, size=(n_frames, len(eq), 3))
    traj = orm.TrajectoryData()
    traj.set_array("positions", positions)
    traj.set_array("cells", np.tile(cell, (n_frames, 1, 1)) if cells is None else cells)
    traj.set_array("steps", np.arange(n_frames) * 10 if steps is None else np.asarray(steps))
    traj.base.attributes.set("symbols", ["Fe"] * len(eq))
    return traj.store() if store else traj


EXAFS_K = np.arange(0.05, 16.0, 0.05)
EXAFS_FT = {"kmin": 3.0, "kmax": 12.0, "kweight": 2, "dk": 1.0, "rmax": 6.0}


def ensemble_archive(n_frames: int = 3, n_sites: int = 2) -> ExafsArchiveData:
    """A stored consolidated ensemble archive (format v4, radius 8 Å) of synthetic chi(k) for
    ``n_frames`` frames and ``n_sites`` absorber sites."""
    chis = {
        (f, s): (0.5 + 0.05 * f + 0.01 * s)
        * np.sin(5.0 * EXAFS_K + 0.3 * s)
        * np.exp(-0.02 * EXAFS_K**2)
        for f in range(n_frames)
        for s in range(n_sites)
    }

    def average(keys):
        return average_chi_arrays(
            [EXAFS_K] * len(keys), [chis[key] for key in keys], k_grid=EXAFS_K
        )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ensemble_results.h5"
        with EnsembleWriter(path, k_grid=EXAFS_K, fourier_params=EXAFS_FT, radius=8.0) as writer:
            overall = average(list(chis))
            writer.set_overall_average(
                EXAFS_K,
                overall.mean,
                chi_std=overall.std,
                n_contributors=overall.n_contributors,
            )
            for f in range(n_frames):
                frame = average([(f, s) for s in range(n_sites)])
                writer.add_frame_average(
                    f, EXAFS_K, frame.mean, n_contributors=frame.n_contributors
                )
            for s in range(n_sites):
                site = average([(f, s) for f in range(n_frames)])
                writer.add_site_average(s, EXAFS_K, site.mean, n_contributors=site.n_contributors)
        return ExafsArchiveData(file=str(path)).store()


def spectrum_file() -> orm.SinglefileData:
    """A stored ASCII experimental spectrum with columns k and chi, read as `labels: k,chi`."""
    chi = 0.6 * np.sin(5.0 * EXAFS_K + 0.25) * np.exp(-0.02 * EXAFS_K**2)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "spectrum.dat"
        np.savetxt(path, np.column_stack([EXAFS_K, chi]), header="k chi")
        return orm.SinglefileData(file=str(path)).store()
