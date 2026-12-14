"""Plot-viewer fixtures: Vega-Lite specs written by Altair and by md_exafs.series_to_vega_lite.

Run inside the aiida-tasks-dev image (it ships altair, pandas and md_exafs):
    podman run --rm -v $PWD/viewers/fixtures:/fix aiida-tasks-dev:exp-compare python /fix/gen_plot.py
Output is deterministic (seeded numpy).
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
from md_exafs import series_to_vega_lite

OUT = Path(__file__).parent
rng = np.random.default_rng(7)


def dump(name: str, spec: dict) -> None:
    (OUT / name).write_text(json.dumps(spec, separators=(",", ":")))
    print(name, (OUT / name).stat().st_size, "bytes")


# (a) multi-panel layered line chart: brush on an overview strip filters the detail panel
# (layered line + points, a rule at the selection), plus a faceted small-multiples panel.
t = np.linspace(0, 20, 200)
frames = []
for name, f, ph in (("Na-Cl", 0.9, 0.0), ("Na-Na", 1.3, 0.6), ("Cl-Cl", 1.7, 1.1)):
    y = np.exp(-t / 14) * np.sin(f * t + ph) + 0.05 * rng.standard_normal(t.size)
    frames.append(pd.DataFrame({"t": t, "y": y, "pair": name}))
df = pd.concat(frames, ignore_index=True)

brush = alt.selection_interval(encodings=["x"], name="brush")
detail_base = alt.Chart(df).encode(
    x=alt.X("t:Q", title="time (ps)", scale=alt.Scale(domain=brush)),
    y=alt.Y("y:Q", title="signal (arb.)"),
    color=alt.Color("pair:N", title="pair"),
)
detail = alt.layer(
    detail_base.mark_line(),
    detail_base.mark_point(size=12, filled=True).transform_filter(alt.datum.t % 2 < 0.1),
    alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 3], color="gray").encode(y="y:Q"),
).properties(width=460, height=170, title="Detail (layered line + points + rule)")
overview = (
    alt.Chart(df)
    .mark_area(opacity=0.5)
    .encode(x=alt.X("t:Q", title="time (ps)"), y=alt.Y("mean(y):Q", title="mean", stack=None), color="pair:N")
    .add_params(brush)
    .properties(width=460, height=50, title="Overview (drag to brush)")
)
facet = (
    alt.Chart(df)
    .mark_line()
    .encode(x="t:Q", y="y:Q", color=alt.Color("pair:N", legend=None))
    .properties(width=140, height=100)
    .facet(column=alt.Column("pair:N", title="per-pair facet"))
)
altair_spec = alt.vconcat(detail, overview, facet).resolve_scale(color="shared")
altair_spec.usermeta = {"view": "demo"}
with alt.data_transformers.disable_max_rows():
    dump("altair_multipanel.vl.json", altair_spec.to_dict())

# (b) real md_exafs spec builder over a synthetic series: chi(k) with a std band and rules,
# and the per-site view with its zoom selections.
k = np.arange(0.0, 12.0, 0.05)
r = np.arange(0.0, 6.0, 0.05)


def chi(shift):
    return np.sin(2 * 2.1 * k + shift) * np.exp(-0.02 * k**2) / (k + 0.5) * k**2 * 0.1


chi_w = chi(0.0)
std = 0.15 * np.abs(chi_w) + 0.01
chir = np.fft.rfft(chi_w, n=2 * r.size)[: r.size]
series = {
    "schema_version": 1,
    "warnings": [],
    "units": {"k": "1/Angstrom", "r": "Angstrom"},
    "ft_params": {"kmin": 2.0, "kmax": 10.0, "dk": 1.0, "window": "hanning", "kweight": 2, "rmax": 5.0},
    "ft_params_source": "archive",
    "ft_defaults": None,
    "ft_limits": None,
    "ft_warnings": [],
    "overall": {
        "k": k.tolist(),
        "chi_weighted": chi_w.tolist(),
        "chi_std_weighted": std.tolist(),
        "n_contributors": np.clip(8 - (k // 2), 1, 8).astype(int).tolist(),
        "r": r.tolist(),
        "chir_mag": np.abs(chir).tolist(),
        "chir_re": chir.real.tolist(),
        "chir_im": chir.imag.tolist(),
    },
    "sites": {
        "shown_indices": [0, 1, 2],
        "total": 3,
        "spectra": [
            {
                "site_idx": i,
                "k": k.tolist(),
                "chi_weighted": chi(0.4 * i).tolist(),
                "r": r.tolist(),
                "chir_mag": np.abs(np.fft.rfft(chi(0.4 * i), n=2 * r.size)[: r.size]).tolist(),
            }
            for i in range(3)
        ],
    },
    "frames": {"shown_indices": [], "total": 0, "spectra": []},
}
dump("exafs_chik.vl.json", series_to_vega_lite(series, view="chi_k"))
dump("exafs_sites.vl.json", series_to_vega_lite(series, view="sites"))
print("altair", alt.__version__)
