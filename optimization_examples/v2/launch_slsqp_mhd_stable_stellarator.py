"""Run independent aspect-ratio searches for the MHD-stable benchmark."""

import argparse
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np
import pydantic

from constellaration import forward_model, initial_guess, problems
from constellaration.geometry import surface_utils
from constellaration.mhd import vmec_settings
from constellaration.omnigeneity import qi_distance
from constellaration.optimization import settings, slsqp_runner
from constellaration.utils import seed_util

MAX_MODE = 7


class Ellipse(NamedTuple):
    aspect_ratio: float
    elongation: float
    rotational_transform: float
    n_field_periods: int


class Search(NamedTuple):
    cap: float
    ellipse: Ellipse
    maxiter: int
    well_modes: int
    mirror_margin: float
    width_weight: float = 300.0


FOUR_PERIOD_9_45 = Ellipse(9.45, 0.3125, -0.209025832555244, 4)
FOUR_PERIOD_13_5 = Ellipse(13.5, 0.2898550724637681, -0.151093429320198, 4)
FOUR_PERIOD_10_95 = Ellipse(10.95, 0.3125, -0.180392156862745, 4)
FIVE_PERIOD_10_45 = Ellipse(10.45, 0.3125, -0.200036805299963, 5)
THREE_PERIOD_10_45 = Ellipse(10.45, 0.3125, -0.185741626794258, 3)
FIVE_PERIOD_17_5 = Ellipse(17.5, 0.3389830508474576, -0.121698640342708, 5)
SIX_PERIOD_18_5 = Ellipse(18.5, 0.2898550724637681, -0.125786515069711, 6)

# One independent search for each member of the saved front.
SEARCHES = (
    Search(
        8.0,
        FOUR_PERIOD_9_45,
        maxiter=99,
        well_modes=8,
        mirror_margin=0.008,
        width_weight=0.0,
    ),
    Search(
        8.5,
        FOUR_PERIOD_9_45,
        maxiter=125,
        well_modes=8,
        mirror_margin=0.008,
        width_weight=0.0,
    ),
    Search(
        9.0,
        FOUR_PERIOD_9_45,
        maxiter=125,
        well_modes=5,
        mirror_margin=0.008,
        width_weight=30.0,
    ),
    Search(10.0, FOUR_PERIOD_13_5, maxiter=176, well_modes=8, mirror_margin=0.007),
    Search(
        10.5,
        FOUR_PERIOD_10_95,
        maxiter=125,
        well_modes=8,
        mirror_margin=0.008,
        width_weight=30.0,
    ),
    Search(12.0, FOUR_PERIOD_13_5, maxiter=176, well_modes=8, mirror_margin=0.007),
    Search(12.5, FIVE_PERIOD_10_45, maxiter=156, well_modes=5, mirror_margin=0.006),
    Search(13.0, THREE_PERIOD_10_45, maxiter=156, well_modes=8, mirror_margin=0.007),
    Search(13.5, FIVE_PERIOD_17_5, maxiter=176, well_modes=5, mirror_margin=0.006),
    Search(14.0, THREE_PERIOD_10_45, maxiter=156, well_modes=8, mirror_margin=0.007),
    Search(14.5, FIVE_PERIOD_17_5, maxiter=176, well_modes=5, mirror_margin=0.006),
    Search(15.0, FOUR_PERIOD_13_5, maxiter=176, well_modes=8, mirror_margin=0.007),
    Search(16.0, FIVE_PERIOD_17_5, maxiter=190, well_modes=8, mirror_margin=0.006),
    Search(16.5, FIVE_PERIOD_17_5, maxiter=176, well_modes=5, mirror_margin=0.006),
    Search(18.0, FIVE_PERIOD_17_5, maxiter=195, well_modes=8, mirror_margin=0.0),
    Search(18.5, FIVE_PERIOD_17_5, maxiter=176, well_modes=5, mirror_margin=0.006),
    Search(19.5, SIX_PERIOD_18_5, maxiter=176, well_modes=5, mirror_margin=0.006),
)


def main(
    output: str | Path = "mhd_stable_candidates.json", *, index: int | None = None
):
    jax.config.update("jax_enable_x64", True)
    searches = SEARCHES if index is None else (SEARCHES[index],)
    candidates = []
    for search in searches:
        candidates.append(_optimize(search))
        # Each run has its own compiled equilibrium and constraint functions.
        jax.clear_caches()
    adapter = pydantic.TypeAdapter(list[problems.Design])
    Path(output).write_bytes(adapter.dump_json(candidates, indent=2) + b"\n")
    return candidates


def _search_constraints(
    metrics: forward_model.ConstellarationMetrics,
    *,
    problem: problems.MHDStableQIStellarator,
    mirror_margin: float,
):
    """Allow for the difference between smoothed and sampled mirror extrema."""
    objective, residuals = problem.alm_objective_constraints(metrics)
    return objective, residuals + np.array([0.0, 0.0, 0.0, mirror_margin, 0.0, 0.0])


def _optimize(search: Search) -> problems.Design:
    seed_util.seed_everything(123)
    initial = problems.Design(
        boundary=initial_guess.generate_rotating_ellipse(*search.ellipse)
    )
    problem = problems.MHDStableQIStellarator(aspect_ratio_upper_bound=search.cap)
    preset = vmec_settings.VmecPresetSettings(fidelity="very_low_fidelity")
    grid = vmec_settings.create_vmec_settings_from_preset(initial.boundary, preset)
    grid.n_poloidal_modes = MAX_MODE + 1
    grid.max_toroidal_mode = MAX_MODE
    (
        grid.n_poloidal_grid_points,
        grid.n_toroidal_grid_points,
    ) = surface_utils.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(
        grid.n_poloidal_modes, grid.max_toroidal_mode
    )
    grid.multigrid_steps[-1].force_tolerance = 1e-15
    config = settings.OptimizationSettings(
        max_poloidal_mode=MAX_MODE,
        max_toroidal_mode=MAX_MODE,
        infinity_norm_spectrum_scaling=1.32,
        spectral_width_weight=search.width_weight,
        optimizer_settings=settings.ScipyMinimizeSettings(
            method="SLSQP",
            bounds_half_width=0.21,
            options={"maxiter": search.maxiter, "ftol": 1e-6, "disp": True},
        ),
        forward_model_settings=forward_model.ConstellarationSettings(
            vmec_preset_settings=preset,
            vmec_settings=grid,
            qi_distance_settings=qi_distance.QIDistanceEvaluationSettings(
                maximum_plane="half_period",
                solve=qi_distance.QIDistanceSettings(
                    mapping_jacobian_margin=0.08, n_alpha=20, n_eta=20, ftol=1e-10
                ),
                midpoint_modes_shape=(2, 6),
                well_modes=search.well_modes,
            ),
        ),
    )
    constraints = (
        partial(
            _search_constraints, problem=problem, mirror_margin=search.mirror_margin
        )
        if search.mirror_margin
        else problem.alm_objective_constraints
    )
    candidate, _ = slsqp_runner.run(initial, config, constraints)
    return candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index",
        type=int,
        choices=range(len(SEARCHES)),
        help="Run one search by its zero-based index.",
    )
    args = parser.parse_args()
    if args.index is None:
        main()
    else:
        main(f"mhd_stable_candidate_{args.index}.json", index=args.index)
