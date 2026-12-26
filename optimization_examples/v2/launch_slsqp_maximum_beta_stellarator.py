"""Run the maximum-beta benchmark with boundary-only adjoint SLSQP."""

import jax

from constellaration import forward_model, initial_guess, problems
from constellaration.mhd import pressure_profile, vmec_settings
from constellaration.omnigeneity import gamma_c, qi
from constellaration.optimization import settings, slsqp_runner
from constellaration.utils import seed_util

OPTIMIZATION_SETTINGS = settings.OptimizationSettings(
    max_poloidal_mode=4,
    max_toroidal_mode=4,
    infinity_norm_spectrum_scaling=1.0,
    optimizer_settings=settings.ScipyMinimizeSettings(
        method="SLSQP",
        bounds_half_width=7e-2,
        options={"maxiter": 50, "ftol": 1e-6, "disp": True},
    ),
    forward_model_settings=forward_model.ConstellarationSettings(
        vmec_preset_settings=vmec_settings.VmecPresetSettings(
            fidelity="very_low_fidelity",
            force_balance_mercier=True,
        ),
        qi_settings=qi.QISettings(),
        # Coarse search grid: matches the seed's reference Gamma_c within 1%.
        gamma_c_settings=gamma_c.GammaCSettings(
            n_field_lines=4,
            n_toroidal_points=48,
            n_pitch_angles=8,
            n_bounce_quadrature_points=8,
            n_extrema_points=24,
            max_wells_per_transit=18,
        ),
        turbulent_settings=None,
    ),
)


def main():
    jax.config.update("jax_enable_x64", True)
    seed_util.seed_everything(123)
    problem = problems.MaximumBetaQIStellarator()
    initial = problems.Design(
        boundary=initial_guess.generate_nae(
            aspect_ratio=12,
            max_elongation=7,
            rotational_transform=1.0,
            mirror_ratio=0.2,
            n_field_periods=5,
            max_poloidal_mode=2,
            max_toroidal_mode=2,
        ),
        pressure=pressure_profile.IntegratedBernsteinProfile(
            axis_pressure=84_100 / 5,
            gradient_logits=(1.4435, 0, -1),
        ),
    )
    return slsqp_runner.run(
        initial, OPTIMIZATION_SETTINGS, problem.alm_objective_constraints
    )


if __name__ == "__main__":
    main()
