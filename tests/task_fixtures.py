"""Database fixtures shared by the task tests: an SSSP pseudo family and a BCC-Fe trajectory."""

from __future__ import annotations

import io

import numpy as np
from aiida import orm
from aiida_pseudo.data.pseudo import UpfData
from aiida_pseudo.groups.family import SsspFamily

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
