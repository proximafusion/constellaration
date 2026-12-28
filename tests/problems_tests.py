import numpy as np
import pytest
import vmecpp
from scipy.constants import mu_0

from constellaration import forward_model, initial_guess, problems
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import (
    ideal_mhd_parameters_utils,
    magnetics_utils,
    pressure_profile,
    vmec_settings,
    vmec_utils,
)


@pytest.fixture
def metrics():
    return forward_model.ConstellarationMetrics(
        aspect_ratio=4,
        aspect_ratio_over_edge_rotational_transform=4,
        max_elongation=2,
        axis_rotational_transform_over_n_field_periods=0.3,
        edge_rotational_transform_over_n_field_periods=0.3,
        axis_magnetic_mirror_ratio=0.1,
        edge_magnetic_mirror_ratio=0.1,
        average_triangularity=0,
        vacuum_well=0,
        minimum_normalized_magnetic_gradient_scale_length=2,
        qi_dudt=1e-5,
        normalized_mercier_profile=(0.01,),
        maximum_j=0.105,
        volume_averaged_beta=0.03,
        beta_peaking_factor=3,
    )


@pytest.mark.parametrize(
    "problem_type",
    [
        problems.SimpleToBuildQIStellarator,
        problems.MaximumBetaQIStellarator,
        problems.SimpleToBuildFiniteBetaQIStellarator,
        problems.MHDStableQIStellarator,
        problems.MHDStableQIStellaratorMedium,
        problems.MHDStableQIStellaratorLoose,
    ],
)
def test_qi_problems_have_the_same_strict_dudt_bound(metrics, problem_type):
    problem = problem_type()
    at_bound = metrics.model_copy(
        update={
            "qi": 0.1,
            "qi_dudt": 1e-5,
            "flux_compression_in_regions_of_bad_curvature": 0.5,
        }
    )
    assert problem.is_feasible(at_bound)
    over_bound = at_bound.model_copy(update={"qi": 0, "qi_dudt": 1.001e-5})
    assert not problem.is_feasible(over_bound)
    assert not problem.is_feasible(at_bound.model_copy(update={"qi_dudt": None}))
    _, good_residuals = problem.alm_objective_constraints(at_bound)
    _, bad_residuals = problem.alm_objective_constraints(over_bound)
    assert good_residuals[2] == pytest.approx(0.0)
    assert bad_residuals[2] == pytest.approx(1e-3, abs=1e-7)
    assert problem.compute_feasibility(over_bound) == pytest.approx(1e-3)
    half = at_bound.model_copy(update={"qi_dudt": 0.5e-5})
    assert problem.alm_objective_constraints(half)[1][2] == pytest.approx(-0.5)


def test_maximum_beta_problem(metrics):
    problem = problems.MaximumBetaQIStellarator()
    at_limit = metrics.model_copy(update={"aspect_ratio": 12.0})
    assert problem.is_feasible(at_limit)
    assert problem.compute_feasibility(at_limit) == 0.0
    assert problem.is_feasible(metrics)
    assert problem.get_objective(metrics) == (0.03, False)
    for name, value in [
        ("aspect_ratio", 12.001),
        ("edge_magnetic_mirror_ratio", 0.301),
        ("edge_magnetic_mirror_ratio", np.nan),
        ("qi_dudt", 1.01e-5),
        ("edge_rotational_transform_over_n_field_periods", 0.224),
        ("max_elongation", 5.01),
        ("normalized_mercier_profile", (-1e-8,)),
        ("maximum_j", 0.09),
        ("qi_dudt", None),
        ("volume_averaged_beta", None),
    ]:
        assert not problem.is_feasible(metrics.model_copy(update={name: value})), name
    only_dudt = metrics.model_copy(update={"qi": 0.01, "qi_dudt": 1e-5})
    assert problem.is_feasible(only_dudt)
    _, residuals = problem.alm_objective_constraints(only_dudt)
    assert residuals[2] == pytest.approx(0.0, abs=1e-7)
    _, residuals = problem.alm_objective_constraints(
        only_dudt.model_copy(update={"qi_dudt": 1e-3})
    )
    assert residuals[2] > 0
    unconstrained = metrics.model_copy(
        update={
            "volume_averaged_beta": 0.001,
            "beta_peaking_factor": None,
        }
    )
    assert problem.is_feasible(unconstrained)
    assert problem.is_feasible(
        metrics.model_copy(update={"edge_magnetic_mirror_ratio": 0.3})
    )
    for transform in (0.225, -0.225):
        assert problem.is_feasible(
            metrics.model_copy(
                update={"edge_rotational_transform_over_n_field_periods": transform}
            )
        )
    assert problem._score(metrics) > problem._score(unconstrained)
    assert (
        problem.n_constraints
        == len(problem._normalized_constraint_violations(metrics))
        == 7
    )


def test_simple_to_build_finite_beta_problem(metrics):
    problem = problems.SimpleToBuildFiniteBetaQIStellarator()
    assert problem.is_feasible(metrics)
    assert problem.get_objective(metrics) == (2, False)
    for name, value in [
        ("aspect_ratio", 6.001),
        ("qi_dudt", 1.01e-5),
        ("edge_rotational_transform_over_n_field_periods", 0.224),
        ("edge_magnetic_mirror_ratio", 0.301),
        ("max_elongation", 5.01),
        ("normalized_mercier_profile", (-1e-8,)),
        ("maximum_j", 0.049),
        ("volume_averaged_beta", 0.01999),
        ("beta_peaking_factor", 2.899),
        ("beta_peaking_factor", 3.101),
        ("beta_peaking_factor", np.nan),
    ]:
        assert not problem.is_feasible(metrics.model_copy(update={name: value})), name
    for name, value in [
        ("aspect_ratio", 6),
        ("volume_averaged_beta", 0.02),
        ("edge_rotational_transform_over_n_field_periods", 0.225),
        ("edge_rotational_transform_over_n_field_periods", -0.225),
        ("beta_peaking_factor", 2.9),
        ("beta_peaking_factor", 3.1),
        ("max_elongation", 5),
        ("edge_magnetic_mirror_ratio", 0.3),
        ("qi_dudt", 1e-5),
    ]:
        assert problem.is_feasible(metrics.model_copy(update={name: value})), name
    higher_beta = metrics.model_copy(update={"volume_averaged_beta": 0.04})
    assert problem.get_objective(higher_beta) == problem.get_objective(metrics)
    assert problem._score(higher_beta) == problem._score(metrics)
    assert (
        problem.n_constraints
        == len(problem._normalized_constraint_violations(metrics))
        == 10
    )


def test_maximum_j_constraint_is_finite_beta_only(metrics):
    for problem, index, lower_bound in (
        (problems.MaximumBetaQIStellarator(), -1, 0.1),
        (problems.SimpleToBuildFiniteBetaQIStellarator(), -4, 0.05),
    ):
        for ratio, expected in ((0.9, 0.1), (1.0, 0.0), (1.2, -0.2)):
            trial = metrics.model_copy(update={"maximum_j": ratio * lower_bound})
            _, residuals = problem.alm_objective_constraints(trial)
            reported = problem._normalized_constraint_violations(trial)
            assert residuals[index] == pytest.approx(expected, abs=1e-7)
            assert reported[index] == pytest.approx(expected, abs=1e-9)
            assert problem.is_feasible(trial) == (ratio >= 1.0)
    for problem in (
        problems.SimpleToBuildQIStellarator(),
        problems.MHDStableQIStellarator(),
    ):
        invalid = metrics.model_copy(update={"maximum_j": -1.0})
        np.testing.assert_array_equal(
            problem.alm_objective_constraints(metrics)[1],
            problem.alm_objective_constraints(invalid)[1],
        )


@pytest.mark.parametrize(
    "problem_type",
    [problems.MaximumBetaQIStellarator, problems.SimpleToBuildFiniteBetaQIStellarator],
)
def test_mercier_residuals_are_derived_from_profile(metrics, problem_type):
    problem = problem_type()
    marginal = metrics.model_copy(update={"normalized_mercier_profile": (0.0,)})
    assert problem.is_feasible(marginal)
    assert problem.compute_feasibility(marginal) == 0.0
    assert problem.alm_objective_constraints(marginal)[1][5] == 0.0
    _, alm_residuals = problem.alm_objective_constraints(metrics)
    reporting_residuals = problem._normalized_constraint_violations(metrics)
    assert alm_residuals[5] == pytest.approx(-0.01)
    assert reporting_residuals[5] == pytest.approx(-0.01)

    metrics = metrics.model_copy(update={"normalized_mercier_profile": (-0.08, 0.08)})
    _, sampled = problem.alm_objective_constraints(metrics)
    np.testing.assert_allclose(sampled[5:7], [0.08, -0.08])
    np.testing.assert_allclose(sampled[:5], alm_residuals[:5])
    np.testing.assert_allclose(sampled[7:], alm_residuals[6:])
    assert problem._normalized_constraint_violations(metrics)[5] == pytest.approx(
        max(sampled[5:7])
    )

    positive = metrics.model_copy(update={"normalized_mercier_profile": (0.005, 0.005)})
    assert problem.is_feasible(positive)
    assert problem._normalized_constraint_violations(positive)[5] == pytest.approx(
        -0.005
    )

    isolated_dip = metrics.model_copy(
        update={"normalized_mercier_profile": (0.03, -0.01, 0.05)}
    )
    _, sampled = problem.alm_objective_constraints(isolated_dip)
    np.testing.assert_allclose(sampled[5:8], [-0.03, -0.04, -0.05])
    assert problem._normalized_constraint_violations(isolated_dip)[5] == pytest.approx(
        max(sampled[5:8])
    )
    assert problem.is_feasible(isolated_dip)

    adjacent_dips = metrics.model_copy(
        update={"normalized_mercier_profile": (0.03, -0.01, -0.02, 0.05)}
    )
    assert problem._normalized_constraint_violations(adjacent_dips)[5] == pytest.approx(
        0.02
    )
    assert not problem.is_feasible(adjacent_dips)

    # On a 21-point full grid, omit s=0.05 but keep s=0.1.
    masked = metrics.model_copy(
        update={"normalized_mercier_profile": (np.nan,) + (0.03,) * 18}
    )
    assert problem.is_feasible(masked)
    _, sampled = problem.alm_objective_constraints(masked)
    assert sampled.size == problem.n_alm_constraints(21) == problem.n_constraints + 17
    np.testing.assert_allclose(sampled[5], -0.03)
    assert not problem.is_feasible(
        masked.model_copy(
            update={"normalized_mercier_profile": (np.nan, -0.01) + (0.03,) * 17}
        )
    )


@pytest.mark.parametrize(
    ("problem_type", "count"),
    [
        (problems.MaximumBetaQIStellarator, 7),
        (problems.SimpleToBuildFiniteBetaQIStellarator, 10),
    ],
)
def test_missing_or_invalid_common_metrics_are_infeasible(metrics, problem_type, count):
    problem = problem_type()
    for name, value in [
        ("qi_dudt", None),
        ("qi_dudt", -1),
        ("qi_dudt", np.nan),
        ("volume_averaged_beta", None),
        ("normalized_mercier_profile", None),
        ("normalized_mercier_profile", ()),
        ("normalized_mercier_profile", (np.nan,)),
        ("maximum_j", None),
        ("maximum_j", np.nan),
    ]:
        invalid = metrics.model_copy(update={name: value})
        assert np.array_equal(
            problem._normalized_constraint_violations(invalid), np.full(count, np.inf)
        )
        assert not problem.is_feasible(invalid)
    assert problem.is_feasible(metrics.model_copy(update={"qi_dudt": 0}))


def test_dudt_scoring_checks_both_planes_but_optimization_defaults_to_start():
    scoring = forward_model.ConstellarationSettings.benchmark_dudt()
    assert scoring.qi_distance_settings is not None
    assert scoring.qi_distance_settings.maximum_plane == "both"
    problem = problems.SimpleToBuildFiniteBetaQIStellarator()
    search = problem._with_required_metrics(forward_model.ConstellarationSettings())
    assert search.qi_distance_settings is not None
    assert search.qi_distance_settings.maximum_plane == "period_start"


def test_candidate_pressure_reaches_forward_model(monkeypatch, metrics):
    boundary = initial_guess.generate_rotating_ellipse(
        aspect_ratio=6, elongation=1.5, rotational_transform=0.4, n_field_periods=4
    )
    pressure = pressure_profile.IntegratedBernsteinProfile(
        axis_pressure=1000, gradient_logits=(1, 2, 3)
    )
    candidate = problems.Design(boundary=boundary, pressure=pressure)

    def evaluate(boundary, ideal_mhd_parameters, settings):
        expected = surface_rz_fourier.to_standard_orientation(
            candidate.boundary, canonicalize_toroidal_origin=True
        )
        np.testing.assert_array_equal(boundary.r_cos, expected.r_cos)
        np.testing.assert_array_equal(boundary.z_sin, expected.z_sin)
        assert ideal_mhd_parameters.pressure == pressure_profile.to_power_series(
            pressure
        )
        assert ideal_mhd_parameters.boundary_toroidal_flux == pytest.approx(
            ideal_mhd_parameters_utils.design_to_ideal_mhd_parameters(
                candidate
            ).boundary_toroidal_flux
        )
        assert ideal_mhd_parameters.toroidal_current.coefficients == [0.0]
        assert settings.qi_settings is None
        assert settings.qi_distance_settings.maximum_plane == "both"
        assert settings.boozer_preset_settings.normalized_toroidal_flux == [0.0, 1.0]
        return metrics

    monkeypatch.setattr(forward_model, "forward_model", evaluate)
    for problem in (
        problems.MaximumBetaQIStellarator(),
        problems.SimpleToBuildFiniteBetaQIStellarator(),
    ):
        assert problem.evaluate(candidate).score > 0


@pytest.mark.parametrize(
    "problem_type",
    [problems.MaximumBetaQIStellarator, problems.SimpleToBuildFiniteBetaQIStellarator],
)
def test_finite_beta_requires_explicit_pressure(problem_type, monkeypatch):
    boundary = initial_guess.generate_rotating_ellipse(
        aspect_ratio=6, elongation=1.5, rotational_transform=0.4, n_field_periods=4
    )

    def unexpected_evaluation(*_args, **_kwargs):
        pytest.fail("missing pressure should be rejected before evaluating VMEC")

    monkeypatch.setattr(forward_model, "forward_model", unexpected_evaluation)
    with pytest.raises(ValueError, match="design with pressure"):
        problem_type().evaluate(problems.Design(boundary=boundary))


def test_design_without_pressure_uses_near_vacuum_inputs():
    boundary = initial_guess.generate_rotating_ellipse(
        aspect_ratio=6, elongation=1.5, rotational_transform=0.4, n_field_periods=4
    )
    design = problems.Design(boundary=boundary)
    assert (
        problems.Design.model_validate_json(design.model_dump_json()).pressure is None
    )
    mhd = ideal_mhd_parameters_utils.design_to_ideal_mhd_parameters(design)
    assert mhd.pressure.coefficients == [1.0, -1.0]
    assert mhd.toroidal_current.coefficients == [0.0]
    area = float(surface_rz_fourier.compute_mean_cross_sectional_area(boundary))
    assert mhd.boundary_toroidal_flux == pytest.approx(area)


@vmecpp.enable_x64(True)
def test_edge_flux_estimate_tracks_geometry_and_pressure():
    boundary = initial_guess.generate_rotating_ellipse(
        aspect_ratio=6, elongation=1.5, rotational_transform=0.4, n_field_periods=4
    )
    area = float(surface_rz_fourier.compute_mean_cross_sectional_area(boundary))

    def flux(p0, logits=(0.0, 0.0, 0.0)):
        candidate = problems.Design(
            boundary=boundary,
            pressure=pressure_profile.IntegratedBernsteinProfile(
                axis_pressure=p0, gradient_logits=logits
            ),
        )
        return ideal_mhd_parameters_utils.design_to_ideal_mhd_parameters(
            candidate
        ).boundary_toroidal_flux

    # Uniform Bernstein weights produce p(s) = p0*(1-s).
    assert flux(1e-6) == pytest.approx(area, rel=1e-10)
    assert flux(10000) == pytest.approx(area * (1 + mu_0 * 5000))
    assert flux(10000, (5, -5, -5)) > flux(10000)


def test_derived_flux_gives_approximately_one_tesla_in_vmec():
    boundary = initial_guess.generate_nae(
        aspect_ratio=10,
        max_elongation=5,
        rotational_transform=0.75,
        mirror_ratio=0.25,
        n_field_periods=3,
        max_poloidal_mode=1,
        max_toroidal_mode=1,
    )
    candidate = problems.Design(
        boundary=boundary,
        pressure=pressure_profile.IntegratedBernsteinProfile(
            axis_pressure=3000, gradient_logits=(2, 0, -1)
        ),
    )
    wout = vmec_utils.run_vmec(
        boundary,
        ideal_mhd_parameters_utils.design_to_ideal_mhd_parameters(candidate),
        vmec_settings.vmec_settings_low_fidelity_fixed_boundary(boundary),
    )
    axis_field = magnetics_utils._magnetic_field_strength_nyquist_resolution(wout)[0]
    assert np.mean(axis_field) == pytest.approx(1.0, rel=0.2)
