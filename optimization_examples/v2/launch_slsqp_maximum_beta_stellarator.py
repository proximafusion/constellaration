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
    max_poloidal_mode=6,
    max_toroidal_mode=6,
    spectral_width_weight=0.08,
    infinity_norm_spectrum_scaling=1.0,
    log_axis_pressure_scaling=20,
    pressure_gradient_logits_scaling=20.0,
    optimizer_settings=settings.ScipyMinimizeSettings(
        method="SLSQP",
        bounds_half_width=1e-1,
        options={"maxiter": 121, "ftol": 1e-6, "disp": True},
    ),
    forward_model_settings=forward_model.ConstellarationSettings(
        vmec_preset_settings=vmec_settings.VmecPresetSettings(
            fidelity="high_fidelity",
            force_balance_mercier=True,
        ),
        turbulent_settings=None,
        boozer_preset_settings=BoozerPresetSettings(
            normalized_toroidal_flux=[0.0, 1.0]
        ),
        qi_distance_settings=qi_distance.QIDistanceEvaluationSettings(
            solve=qi_distance.QIDistanceSettings(
                mapping_jacobian_margin=0.14, n_alpha=20, n_eta=20, ftol=1e-10
            ),
            midpoint_modes_shape=(2, 5),
            well_modes=7,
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
    config = OPTIMIZATION_SETTINGS.model_copy(deep=True)
    model = config.forward_model_settings
    model.vmec_settings = vmec_settings.create_vmec_settings_from_preset(
        initial.boundary, model.vmec_preset_settings
    )
    model.vmec_settings.multigrid_steps[-1].force_tolerance = 1e-14
    candidate, result = slsqp_runner.run(
        initial, config, problem.alm_objective_constraints
    )
    submission.save_design(candidate, output)
    return candidate, result


if __name__ == "__main__":
    main()
