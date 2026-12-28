"""Run adjoint SLSQP for maximum beta over boundary and pressure."""

from pathlib import Path

import jax

from constellaration import forward_model, initial_guess, problems
from constellaration.boozer.boozer import BoozerPresetSettings
from constellaration.mhd import pressure_profile, vmec_settings
from constellaration.omnigeneity import qi_distance
from constellaration.optimization import settings, slsqp_runner
from constellaration.utils import seed_util, submission

OPTIMIZATION_SETTINGS = settings.OptimizationSettings(
    max_poloidal_mode=4,
    max_toroidal_mode=4,
    spectral_width_weight=1e-3,
    infinity_norm_spectrum_scaling=1.0,
    log_axis_pressure_scaling=20,
    pressure_gradient_logits_scaling=20.0,
    optimizer_settings=settings.ScipyMinimizeSettings(
        method="SLSQP",
        bounds_half_width=1e-1,
        options={"maxiter": 500, "ftol": 1e-6, "disp": True},
    ),
    forward_model_settings=forward_model.ConstellarationSettings(
        vmec_preset_settings=vmec_settings.VmecPresetSettings(
            fidelity="very_low_fidelity",
            force_balance_mercier=True,
        ),
        turbulent_settings=None,
        boozer_preset_settings=BoozerPresetSettings(
            normalized_toroidal_flux=[0.0, 1.0]
        ),
        qi_distance_settings=qi_distance.QIDistanceEvaluationSettings(
            solve=qi_distance.QIDistanceSettings(
                mapping_jacobian_margin=3e-2, n_alpha=48
            ),
        ),
    ),
)


def main(output: str | Path = "max_beta_candidate.json"):
    jax.config.update("jax_enable_x64", True)
    seed_util.seed_everything(123)
    problem = problems.MaximumBetaQIStellarator()
    initial = problems.Design(
        boundary=initial_guess.generate_rotating_ellipse(
            aspect_ratio=12,
            elongation=4,
            rotational_transform=0.5,
            n_field_periods=5,
        ),
        pressure=pressure_profile.IntegratedBernsteinProfile(
            axis_pressure=12164,
            gradient_logits=(0.0, 0.0, 0.0, 0.0),
        ),
    )
    candidate, result = slsqp_runner.run(
        initial, OPTIMIZATION_SETTINGS, problem.alm_objective_constraints
    )
    submission.save_design(candidate, output)
    return candidate, result


if __name__ == "__main__":
    main()
