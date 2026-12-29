"""Run the geometrical benchmark with adjoint SLSQP from a rotating ellipse."""

from pathlib import Path

import jax

from constellaration import forward_model, initial_guess, problems
from constellaration.mhd import vmec_settings
from constellaration.optimization import settings, slsqp_runner
from constellaration.utils import seed_util, submission

OPTIMIZATION_SETTINGS = settings.OptimizationSettings(
    max_poloidal_mode=6,
    max_toroidal_mode=6,
    infinity_norm_spectrum_scaling=0.55,
    optimizer_settings=settings.ScipyMinimizeSettings(
        method="SLSQP",
        bounds_half_width=0.14,
        options={"maxiter": 90, "ftol": 1e-6, "disp": True},
    ),
    forward_model_settings=forward_model.ConstellarationSettings(
        vmec_preset_settings=vmec_settings.VmecPresetSettings(
            fidelity="very_low_fidelity"
        ),
        qi_settings=None,
        turbulent_settings=None,
    ),
)


def main(output: str | Path = "geometrical_candidate.json"):
    jax.config.update("jax_enable_x64", True)
    seed_util.seed_everything(123)
    problem = problems.GeometricalProblem()
    initial = problems.Design(
        boundary=initial_guess.generate_rotating_ellipse(
            aspect_ratio=4.0,
            elongation=1.35,
            rotational_transform=1.065,
            n_field_periods=3,
        )
    )
    candidate, result = slsqp_runner.run(
        initial, OPTIMIZATION_SETTINGS, problem.alm_objective_constraints
    )
    submission.save_design(candidate, output)
    return candidate, result


if __name__ == "__main__":
    main()
