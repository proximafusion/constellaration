"""Run from the repo root with
PYTHONPATH=src python notebooks/neutron_wall_load_convergence.py.

One fixed low-fidelity VMEC equilibrium, 1 MW uniform source. Each sweep
changes one parameter group while holding the others at the common anchor.
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from constellaration.geometry import neutron_wall_load as nwl
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import ideal_mhd_parameters, vmec_settings, vmec_utils

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_suffix("")


def study():
    path = ROOT / "tests/geometry/test_data/test_boundary_1.json"
    b = surface_rz_fourier.SurfaceRZFourier.model_validate(json.loads(path.read_text()))
    eq = vmec_utils.run_vmec(
        boundary=b,
        mhd_parameters=ideal_mhd_parameters.boundary_to_ideal_mhd_parameters(b),
        vmec_settings=vmec_settings.create_vmec_settings_from_preset(
            b, settings=vmec_settings.VmecPresetSettings(fidelity="low_fidelity")
        ),
    )
    r, z = b.r_cos.copy(), b.z_sin.copy()
    r[1:] *= 1.2
    z[1:] *= 1.2
    wall = surface_rz_fourier.SurfaceRZFourier(
        r_cos=r, z_sin=z, n_field_periods=b.n_field_periods
    )
    cache = {}
    anchor = [8, 40, 16]
    with OUT.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sweep",
                "polar",
                "azimuth",
                "steps",
                "theta",
                "phi",
                "peak_MW_m2",
                "peaking_factor",
                "balance_error",
            ]
        )
        for axis, levels in enumerate(
            ([4, 8, 12, 16], [10, 20, 40, 80], [8, 16, 24, 32])
        ):
            for level in levels:
                config = anchor.copy()
                config[axis] = level
                p, steps, t = config
                key = (p, 4 * p, steps, t, t // 2)
                if key not in cache:
                    settings = nwl.NeutronWallLoadSettings(
                        n_polar_directions=p,
                        n_azimuthal_directions=4 * p,
                        n_steps_per_minor_radius=steps,
                        n_theta_wall=t,
                        n_phi_wall=t // 2,
                    )
                    result = nwl.compute_neutron_wall_load(eq, wall, 1e6, settings)
                    cache[key] = (
                        result.peak_wall_load / 1e6,
                        result.peaking_factor,
                        result.power_balance_error,
                    )
                writer.writerow([axis, *key, *cache[key]])
                stream.flush()
                print(key, cache[key], flush=True)


def plot():
    with OUT.with_suffix(".csv").open() as stream:
        data = list(csv.DictReader(stream))
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    for j, (field, label) in enumerate(
        [
            ("polar", "Polar order (azimuth = 4×)"),
            ("steps", "Steps per minor radius"),
            ("theta", "Wall θ points (φ = θ/2)"),
        ]
    ):
        rows = [r for r in data if int(r["sweep"]) == j]
        x = [int(r[field]) for r in rows]
        for i, (metric, title) in enumerate(
            [
                ("peak_MW_m2", "Peak (MW/m²)"),
                ("peaking_factor", "Peaking factor"),
                ("balance_error", "Absolute power error (%)"),
            ]
        ):
            ax = axes[i, j]
            y = [float(r[metric]) for r in rows]
            if i == 2:
                y = [100 * abs(v) for v in y]
            ax.plot(x, y, "o-", color=["#145681", "#14755c", "#b54d29"][i])
            ax.set_xticks(x)
            ax.grid(alpha=0.22)
            ax.ticklabel_format(axis="y", useOffset=False)
            if j == 0:
                ax.set_ylabel(title)
            if i == 2:
                ax.set_xlabel(label)
    fig.suptitle("Stellarator boundary 1   /   1 MW uniform source   /   1.2× wall")
    fig.savefig(OUT.with_suffix(".png"), dpi=160)


if __name__ == "__main__":
    study()
    plot()
