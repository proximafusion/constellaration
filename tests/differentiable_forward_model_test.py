import jax
import jax.numpy as jnp
import numpy as np
import vmecpp

from constellaration import differentiable_forward_model, forward_model, problems
from constellaration.boozer.boozer import BoozerPresetSettings
from constellaration.mhd import (
    ideal_mhd_parameters_utils,
    pressure_profile,
    vmec_settings,
    vmec_utils,
)
from constellaration.omnigeneity import qi_distance
from tests.equilibrium_reference_test import reference_inputs
from tests.utils.vmec_utils_test import assert_directional_derivative


def case():
    boundary, _, settings = reference_inputs("finite_beta")
    design = problems.Design(
        boundary=boundary,
        pressure=pressure_profile.IntegratedBernsteinProfile(
            axis_pressure=3000,
            gradient_logits=(0.35, -0.4),
        ),
    )
    settings.vmec_settings = vmec_settings.VmecSettings(
        n_poloidal_modes=4,
        max_toroidal_mode=3,
        n_poloidal_grid_points=20,
        n_toroidal_grid_points=18,
        multigrid_steps=[
            vmec_settings.VmecMultiGridStep(
                n_flux_surfaces=ns,
                force_tolerance=1e-21,
                n_max_iterations=18000,
            )
            for ns in (15, 29)
        ],
        time_step=0.5,
    )
    assert settings.qi_settings is not None
    assert settings.turbulent_settings is not None
    settings.qi_settings = settings.qi_settings.model_copy(
        update=dict(
            n_field_lines=19,
            n_toroidal_points=161,
            n_field_contours=101,
            n_output_toroidal_points=191,
        )
    )
    settings.turbulent_settings = settings.turbulent_settings.model_copy(
        update=dict(
            n_field_lines=29,
            n_toroidal_points=32,
        )
    )
    return design, settings


def test_differentiable_model_passes_pressure_and_edge_flux(monkeypatch):
    reference, settings = case()
    mhd = ideal_mhd_parameters_utils.design_to_ideal_mhd_parameters(reference)
    observed: list[vmec_utils.VmecppWOut] = []
    evaluate = forward_model._metrics_from_equilibrium

    def record_equilibrium(equilibrium, *args):
        observed.append(equilibrium)
        return evaluate(equilibrium, *args)

    monkeypatch.setattr(forward_model, "_metrics_from_equilibrium", record_equilibrium)
    with vmecpp.enable_x64(True):
        differentiable_forward_model.make_forward_model(reference, settings)(reference)
        [equilibrium] = observed
        assert equilibrium.phi.dtype == jnp.float64
        np.testing.assert_allclose(
            equilibrium.phi[-1], mhd.boundary_toroidal_flux, rtol=1e-12
        )
        s = (np.arange(equilibrium.pres.size - 1) + 0.5) / (equilibrium.pres.size - 1)
        pressure = np.polynomial.polynomial.polyval(s, mhd.pressure.coefficients)
        np.testing.assert_allclose(equilibrium.pres[1:], pressure, rtol=1e-12)


def test_differentiable_metrics_expose_full_mercier_profile():
    reference, settings = case()
    with vmecpp.enable_x64(True):
        model = jax.jit(
            differentiable_forward_model.make_forward_model(reference, settings)
        )
        metrics = model(reference)
        profile = jnp.asarray(metrics.normalized_mercier_profile)
        assert profile.shape == (27,)
        assert profile.dtype == jnp.float64
        assert np.all(np.isfinite(profile))
        np.testing.assert_array_equal(
            metrics.to_reporting_metrics().normalized_mercier_profile, profile
        )
        assert metrics.qi is not None
        assert metrics.flux_compression_in_regions_of_bad_curvature is not None


def test_differentiable_maximum_j_matches_reporting(monkeypatch):
    reference, settings = case()
    settings.qi_settings = None
    settings.turbulent_settings = None
    settings.boozer_preset_settings = BoozerPresetSettings(
        normalized_toroidal_flux=[0.23, 0.71]
    )
    observed = []
    evaluate = forward_model._metrics_from_equilibrium

    def record_equilibrium(equilibrium, settings, spectrum, *args):
        observed.append((equilibrium, spectrum))
        return evaluate(equilibrium, settings, spectrum, *args)

    monkeypatch.setattr(forward_model, "_metrics_from_equilibrium", record_equilibrium)
    with vmecpp.enable_x64(True):
        model = differentiable_forward_model.make_forward_model(reference, settings)
        metrics = model(reference)
        [(equilibrium, spectrum)] = observed
        reported = forward_model.metrics_from_equilibrium(equilibrium, settings)
        assert metrics.maximum_j is not None
        assert reported.maximum_j is not None
        assert np.isfinite(metrics.maximum_j)
        np.testing.assert_allclose(metrics.maximum_j, reported.maximum_j, rtol=1e-12)
        monkeypatch.setattr(forward_model, "_metrics_from_equilibrium", evaluate)

        r = jnp.asarray(reference.boundary.r_cos)

        def margin(t):
            boundary = reference.boundary.model_copy(
                update={"r_cos": r.at[1, 1].add(0.06 * t)}
            )
            return model(reference.model_copy(update={"boundary": boundary})).maximum_j

        assert_directional_derivative(margin, steps=(2e-5, 1e-5), rtol=2e-3, atol=3e-5)

        fitted_on = []

        def fit(bmnc, iota, *_):
            fitted_on.append((bmnc, iota))
            return 0.5e-5

        monkeypatch.setattr(qi_distance, "fitted_qi_distance", fit)
        settings.qi_distance_settings = qi_distance.QIDistanceEvaluationSettings()
        fitted = model(reference)
        [(bmnc, iota)] = fitted_on
        np.testing.assert_array_equal(bmnc, spectrum.bmnc_b[:, -1])
        assert iota == spectrum.iota[-1]
        assert fitted.qi_dudt == 0.5e-5


def test_all_alm_objectives_and_constraints_are_differentiable():
    reference, settings = case()
    formulations = [
        problems.GeometricalProblem(),
        problems.SimpleToBuildQIStellarator(),
        problems.MHDStableQIStellarator(),
        problems.MHDStableQIStellaratorMedium(),
        problems.MHDStableQIStellaratorLoose(),
        problems.MaximumBetaQIStellarator(),
        problems.SimpleToBuildFiniteBetaQIStellarator(),
    ]
    profile = reference.pressure
    assert profile is not None
    settings.boozer_preset_settings = BoozerPresetSettings(
        normalized_toroidal_flux=[0.23, 0.71]
    )
    with vmecpp.enable_x64(True):
        model = differentiable_forward_model.make_forward_model(reference, settings)
        r = jnp.asarray(reference.boundary.r_cos)

        def evaluate(t):
            boundary = reference.boundary.model_copy(
                update={"r_cos": r.at[1, 1].add(0.06 * t)}
            )
            pressure = profile.model_copy(
                update={
                    "axis_pressure": profile.axis_pressure * jnp.exp(0.20 * t),
                    "gradient_logits": (0.35 + 0.1 * t, -0.4),
                }
            )
            metrics = model(
                problems.Design.model_construct(boundary=boundary, pressure=pressure)
            )
            # The fixture requests Goodman QI. Exercise the constraint assembly
            # with a valid Dudt value without refitting a target on each re-solve.
            metrics.qi_dudt = 0.5e-5
            values = [
                problem.alm_objective_constraints(metrics) for problem in formulations
            ]
            return jnp.concatenate(
                [jnp.concatenate((jnp.atleast_1d(obj), cons)) for obj, cons in values]
            )

        # Individual Mercier samples amplify VMEC re-solve noise.
        # Allow the observed cross-platform noise floor near zero while
        # keeping the relative check for larger derivatives.
        assert_directional_derivative(
            evaluate, steps=(2e-5, 1e-5), rtol=2e-3, atol=3e-5
        )


def test_differentiable_model_preserves_boundary_coordinates(monkeypatch) -> None:
    reference, settings = case()
    observed: list[vmec_utils.VmecppWOut] = []
    evaluate = forward_model._metrics_from_equilibrium

    def record_equilibrium(equilibrium, *args):
        observed.append(equilibrium)
        return evaluate(equilibrium, *args)

    monkeypatch.setattr(forward_model, "_metrics_from_equilibrium", record_equilibrium)
    settings.qi_settings = None
    settings.boozer_preset_settings = None
    boundary = reference.boundary
    sign = np.where(boundary.toroidal_modes % 2, -1, 1)
    shifted = reference.model_copy(
        update={
            "boundary": boundary.model_copy(
                update={"r_cos": boundary.r_cos * sign, "z_sin": boundary.z_sin * sign}
            )
        }
    )
    with vmecpp.enable_x64(True):
        model = differentiable_forward_model.make_forward_model(reference, settings)
        for design in (reference, shifted):
            model(design)
            equilibrium = observed.pop()
            # VMEC's second Fourier mode is m=0, n=1.
            np.testing.assert_allclose(
                equilibrium.rmnc[1, -1],
                design.boundary.r_cos[0, boundary.max_toroidal_mode + 1],
                rtol=0,
                atol=8 * np.finfo(float).eps,
            )


def test_fitted_dudt_constraint_end_to_end_gradient() -> None:
    reference, settings = case()
    settings.qi_settings = None
    settings.turbulent_settings = None
    # Keep the inner fit small so independent re-solves track the same minimum.
    settings.qi_distance_settings = qi_distance.QIDistanceEvaluationSettings(
        midpoint_modes_shape=(1, 2), well_modes=3
    )
    problem = problems.SimpleToBuildQIStellarator()
    with vmecpp.enable_x64(True):
        model = differentiable_forward_model.make_forward_model(reference, settings)
        r = jnp.asarray(reference.boundary.r_cos)

        def residual(t):
            boundary = reference.boundary.model_copy(
                update={"r_cos": r.at[1, 1].add(0.06 * t)}
            )
            metrics = model(reference.model_copy(update={"boundary": boundary}))
            _, constraints = problem.alm_objective_constraints(metrics)
            return constraints[2]

        # Each perturbation re-solves VMEC, transforms to Boozer and refits Dudt.
        assert_directional_derivative(residual, steps=(2e-4, 1e-4))


def test_compression_end_to_end_gradient() -> None:
    reference, settings = case()
    settings.qi_settings = None
    settings.boozer_preset_settings = None
    with vmecpp.enable_x64(True):
        model = differentiable_forward_model.make_forward_model(reference, settings)
        r_cos = jnp.asarray(reference.boundary.r_cos)

        def metric(t: jax.Array) -> jax.Array:
            boundary = reference.boundary.model_copy(
                update={"r_cos": r_cos.at[1, 1].add(0.06 * t)}
            )
            metrics = model(reference.model_copy(update={"boundary": boundary}))
            compression = metrics.flux_compression_in_regions_of_bad_curvature
            assert compression is not None
            return jnp.asarray(compression)

        # Smaller differences amplify VMEC convergence noise on the long flux tube.
        assert_directional_derivative(metric, steps=(1e-4, 5e-5))
