"""Run the geometrical benchmark with adjoint SLSQP from a rotating ellipse."""

from pathlib import Path

import jax

from constellaration import forward_model, initial_guess, problems
from constellaration.mhd import vmec_settings
from constellaration.optimization import settings, slsqp_runner
from constellaration.utils import submission

OPTIMIZATION_SETTINGS = settings.OptimizationSettings(
    max_poloidal_mode=4,
    max_toroidal_mode=4,
    infinity_norm_spectrum_scaling=1.0,
    optimizer_settings=settings.ScipyMinimizeSettings(
        method="SLSQP",
        bounds_half_width=5e-2,
        options={"maxiter": 50, "ftol": 1e-6, "disp": True},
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
    problem = problems.GeometricalProblem()
    initial = problems.Design(
        boundary=initial_guess.generate_rotating_ellipse(
            aspect_ratio=4.0,
            elongation=4.0,
            rotational_transform=0.3 * 3,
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
