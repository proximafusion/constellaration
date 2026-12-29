"""Run adjoint SLSQP for the simple-to-build boundary problem."""

from pathlib import Path

import jax

from constellaration import forward_model, initial_guess, problems
from constellaration.geometry import surface_utils
from constellaration.mhd import vmec_settings
from constellaration.omnigeneity import qi_distance
from constellaration.optimization import settings, slsqp_runner
from constellaration.utils import seed_util, submission

OPTIMIZATION_SETTINGS = settings.OptimizationSettings(
    max_poloidal_mode=8,
    max_toroidal_mode=8,
    infinity_norm_spectrum_scaling=1.28,
    optimizer_settings=settings.ScipyMinimizeSettings(
        method="SLSQP",
        bounds_half_width=0.27,
        options={"maxiter": 65, "ftol": 1e-6, "disp": True},
    ),
    forward_model_settings=forward_model.ConstellarationSettings(
        vmec_preset_settings=vmec_settings.VmecPresetSettings(
            fidelity="very_low_fidelity"
        ),
        turbulent_settings=None,
        qi_distance_settings=qi_distance.QIDistanceEvaluationSettings(
            solve=qi_distance.QIDistanceSettings(
                mapping_jacobian_margin=0.08, n_alpha=20, n_eta=20, ftol=1e-10
            ),
            midpoint_modes_shape=(2, 6),
            well_modes=8,
        ),
    ),
)


def main(output: str | Path = "simple_to_build_candidate.json"):
    jax.config.update("jax_enable_x64", True)
    seed_util.seed_everything(123)
    problem = problems.SimpleToBuildQIStellarator()
    initial = problems.Design(
        boundary=initial_guess.generate_rotating_ellipse(
            aspect_ratio=10.45,
            elongation=3.2,
            rotational_transform=0.359425837320574,
            n_field_periods=3,
        )
    )
    config = OPTIMIZATION_SETTINGS.model_copy(deep=True)
    model = config.forward_model_settings
    grid = vmec_settings.create_vmec_settings_from_preset(
        initial.boundary, model.vmec_preset_settings
    )
    # The ellipse only has first harmonics. Reserve the full search basis in VMEC.
    grid.n_poloidal_modes = config.max_poloidal_mode + 1
    grid.max_toroidal_mode = config.max_toroidal_mode
    (
        grid.n_poloidal_grid_points,
        grid.n_toroidal_grid_points,
    ) = surface_utils.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(
        grid.n_poloidal_modes, grid.max_toroidal_mode
    )
    grid.multigrid_steps[-1].force_tolerance = 1e-15
    model.vmec_settings = grid
    candidate, result = slsqp_runner.run(
        initial, config, problem.alm_objective_constraints
    )
    submission.save_design(candidate, output)
    return candidate, result


if __name__ == "__main__":
    main()
