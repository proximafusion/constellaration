"""Optimize a compact finite-beta QI stellarator from a rotating ellipse."""

import argparse
from pathlib import Path

import jax
import numpy as np

from constellaration import forward_model, initial_guess, problems
from constellaration.boozer.boozer import BoozerPresetSettings
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import pressure_profile, vmec_settings
from constellaration.omnigeneity import qi_distance
from constellaration.optimization import settings, slsqp_runner
from constellaration.utils import seed_util, submission

PROBLEM = problems.SimpleToBuildFiniteBetaQIStellarator()
CHECKPOINT = Path(__file__).with_name("checkpoints") / "compact_step_106.json"


def _settings(
    design: problems.Design, *, polish: bool
) -> settings.OptimizationSettings:
    preset = vmec_settings.VmecPresetSettings(
        fidelity="high_fidelity", force_balance_mercier=True
    )
    grid = vmec_settings.create_vmec_settings_from_preset(design.boundary, preset)
    grid.multigrid_steps[-1].force_tolerance = 1e-15 if polish else 1e-13
    if polish:
        # The maximum lies half a period from the standard toroidal origin.
        fit = qi_distance.QIDistanceEvaluationSettings(maximum_plane="half_period")
    else:
        fit = qi_distance.QIDistanceEvaluationSettings(
            solve=qi_distance.QIDistanceSettings(
                mapping_jacobian_margin=0.09, n_alpha=24, n_eta=24, ftol=1e-10
            ),
            midpoint_modes_shape=(2, 6),
            well_modes=8,
        )
    return settings.OptimizationSettings(
        max_poloidal_mode=6,
        max_toroidal_mode=6,
        spectral_width_weight=20.0,
        infinity_norm_spectrum_scaling=0.5 if polish else 0.85,
        log_axis_pressure_scaling=4.04255319,
        pressure_gradient_logits_scaling=5.95744681,
        optimizer_settings=settings.ScipyMinimizeSettings(
            method="SLSQP",
            bounds_half_width=4e-6 if polish else 0.141,
            options={
                "maxiter": 2 if polish else 106,
                "ftol": 1e-10 if polish else 1e-6,
                "disp": True,
            },
        ),
        forward_model_settings=forward_model.ConstellarationSettings(
            vmec_preset_settings=preset,
            vmec_settings=grid,
            turbulent_settings=None,
            boozer_preset_settings=BoozerPresetSettings(
                normalized_toroidal_flux=[0.0, 1.0]
            ),
            qi_distance_settings=fit,
        ),
    )


def _polish_objective_constraints(metrics: forward_model.ConstellarationMetrics):
    """Leave room for the sampled mirror extrema and the final equilibrium solve."""
    objective, residuals = PROBLEM.alm_objective_constraints(metrics)
    margins = np.full(residuals.shape, 5e-6)
    # The first five bounds are aspect ratio, transform, Dudt, mirror and elongation.
    margins[2:5] = [0.0, 0.018, 2e-5]
    # One residual per Mercier sample precedes maximum-J, beta and both peaking bounds.
    margins[5:-4] = 2.5e-5
    return objective, residuals + margins


def main(
    output: str | Path = "simple_to_build_finite_beta_candidate.json",
    *,
    from_checkpoint: bool = False,
):
    jax.config.update("jax_enable_x64", True)
    seed_util.seed_everything(123)
    if from_checkpoint:
        checkpoint = problems.Design.model_validate_json(CHECKPOINT.read_bytes())
    else:
        initial = problems.Design(
            boundary=initial_guess.generate_rotating_ellipse(
                aspect_ratio=6.65,
                elongation=3.75,
                rotational_transform=0.689323308270677,
                n_field_periods=3,
            ),
            pressure=pressure_profile.IntegratedBernsteinProfile(
                axis_pressure=29_500,
                gradient_logits=(1.75, 2.1, 1.05, 0.0),
            ),
        )
        checkpoint, _ = slsqp_runner.run(
            initial, _settings(initial, polish=False), PROBLEM.alm_objective_constraints
        )

    boundary = surface_rz_fourier.to_standard_orientation(
        checkpoint.boundary, canonicalize_toroidal_origin=True
    )
    restart = checkpoint.model_copy(update={"boundary": boundary})
    candidate, result = slsqp_runner.run(
        restart, _settings(restart, polish=True), _polish_objective_constraints
    )
    submission.save_design(candidate, output)
    return candidate, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-checkpoint", action="store_true", help="Polish the saved step 106."
    )
    main(from_checkpoint=parser.parse_args().from_checkpoint)
