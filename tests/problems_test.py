from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest

from constellaration import forward_model, mhd_stable_qi_scoring, problems
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import ideal_mhd_parameters_utils, pressure_profile, vmec_utils
from constellaration.optimization import (
    augmented_lagrangian_runner,
    scipy_minimize_runner,
)


def test_geometrical_problem_is_feasible() -> None:
    problem = problems.GeometricalProblem()
    feasible_metrics = _get_test_metrics()
    assert problem.is_feasible(feasible_metrics)

    not_feasible_metrics = feasible_metrics.model_copy(update=dict(aspect_ratio=6.0))
    assert not problem.is_feasible(not_feasible_metrics)


def test_geometrical_problem_score() -> None:
    problem = problems.GeometricalProblem()
    feasible_metrics = _get_test_metrics()
    assert problem._score(feasible_metrics) == (
        1.0 - (feasible_metrics.max_elongation - 1.0) / (10.0 - 1.0)
    )


def test_simple_to_build_problem_is_feasible() -> None:
    problem = problems.SimpleToBuildQIStellarator()
    feasible_metrics = _get_test_metrics()
    assert problem.is_feasible(feasible_metrics)

    assert problem.is_feasible(feasible_metrics.model_copy(update={"qi_dudt": 1e-5}))
    assert not problem.is_feasible(
        feasible_metrics.model_copy(update={"qi_dudt": 1.001e-5})
    )

    not_feasible_metrics = feasible_metrics.model_copy(update=dict(aspect_ratio=11.0))
    assert not problem.is_feasible(not_feasible_metrics)


def test_simple_to_build_problem_score() -> None:
    problem = problems.SimpleToBuildQIStellarator()
    feasible_metrics = _get_test_metrics()
    assert problem._score(feasible_metrics) == (
        feasible_metrics.minimum_normalized_magnetic_gradient_scale_length / 20.0
    )


def test_mhd_stable_problem_is_feasible() -> None:
    problem = problems.MHDStableQIStellarator()
    feasible_metrics = _get_test_metrics()
    assert problem.is_feasible(feasible_metrics)

    not_feasible_metrics = feasible_metrics.model_copy(
        update=dict(flux_compression_in_regions_of_bad_curvature=1.0)
    )
    assert not problem.is_feasible(not_feasible_metrics)


def test_mhd_stable_problem_score_dominated_set() -> None:
    problem = problems.MHDStableQIStellarator()

    candidates: list[forward_model.ConstellarationMetrics] = []
    for aspect_ratio in [30.0, 40.0, 50.0]:
        for minimum_normalized_magnetic_gradient_scale_length in [-1.0, -2.0]:
            metrics = _get_test_metrics().model_copy(
                update=dict(
                    aspect_ratio=aspect_ratio,
                    minimum_normalized_magnetic_gradient_scale_length=minimum_normalized_magnetic_gradient_scale_length,
                )
            )
            candidates.append(metrics)

    assert problem._score(candidates) == 0.0


def test_mhd_stable_problem_score_non_dominated_set() -> None:
    problem = problems.MHDStableQIStellarator()

    candidates: list[forward_model.ConstellarationMetrics] = []
    for aspect_ratio in [5.0, 6.0, 7.0]:
        for minimum_normalized_magnetic_gradient_scale_length in [2.0, 3.0]:
            metrics = _get_test_metrics().model_copy(
                update=dict(
                    aspect_ratio=aspect_ratio,
                    minimum_normalized_magnetic_gradient_scale_length=minimum_normalized_magnetic_gradient_scale_length,
                )
            )
            candidates.append(metrics)

    assert problem._score(candidates) > 0.0


def test_mhd_stable_problem_score_non_dominated_set_infeasible() -> None:
    problem = problems.MHDStableQIStellarator()

    candidates: list[forward_model.ConstellarationMetrics] = []
    for aspect_ratio in [5.0, 6.0, 7.0]:
        for minimum_normalized_magnetic_gradient_scale_length in [2.0, 3.0]:
            metrics = _get_test_metrics().model_copy(
                update=dict(
                    aspect_ratio=aspect_ratio,
                    minimum_normalized_magnetic_gradient_scale_length=minimum_normalized_magnetic_gradient_scale_length,
                    flux_compression_in_regions_of_bad_curvature=1.0,
                )
            )
            candidates.append(metrics)

    assert problem._score(candidates) == 0.0


def test_mhd_stable_medium_admits_relaxed_iota_and_negative_vacuum_well() -> None:
    metrics = _get_test_metrics().model_copy(
        update=dict(
            edge_rotational_transform_over_n_field_periods=0.21,
            vacuum_well=-0.02,
        )
    )
    assert not problems.MHDStableQIStellarator().is_feasible(metrics)
    assert problems.MHDStableQIStellaratorMedium().is_feasible(metrics)


def test_mhd_stable_loose_admits_relaxed_mirror_flux_and_vacuum_well() -> None:
    metrics = _get_test_metrics().model_copy(
        update=dict(
            edge_rotational_transform_over_n_field_periods=0.16,
            edge_magnetic_mirror_ratio=0.28,
            flux_compression_in_regions_of_bad_curvature=1.05,
            vacuum_well=-0.04,
        )
    )
    assert not problems.MHDStableQIStellarator().is_feasible(metrics)
    assert not problems.MHDStableQIStellaratorMedium().is_feasible(metrics)
    assert problems.MHDStableQIStellaratorLoose().is_feasible(metrics)


def test_mhd_stable_tight_unchanged_after_adding_medium_and_loose() -> None:
    # Sanity check that the leaderboard-facing class still exposes the same defaults.
    tight = problems.MHDStableQIStellarator()
    assert tight._edge_rotational_transform_over_n_field_periods_lower_bound == 0.25
    assert tight._dudt_qi_upper_bound == 1e-5
    assert tight._edge_magnetic_mirror_ratio_upper_bound == 0.25
    assert tight._flux_compression_in_regions_of_bad_curvature_upper_bound == 0.9
    assert tight._vacuum_well_lower_bound == 0.0


def _get_test_metrics() -> forward_model.ConstellarationMetrics:
    return forward_model.ConstellarationMetrics(
        aspect_ratio=4.0,
        axis_magnetic_mirror_ratio=0.1,
        aspect_ratio_over_edge_rotational_transform=8.0,
        axis_rotational_transform_over_n_field_periods=0.2,
        average_triangularity=-0.6,
        edge_rotational_transform_over_n_field_periods=0.3,
        max_elongation=4.0,
        qi_dudt=1e-5,
        edge_magnetic_mirror_ratio=0.1,
        flux_compression_in_regions_of_bad_curvature=0.8,
        vacuum_well=0.1,
        minimum_normalized_magnetic_gradient_scale_length=0.5,
    )


@pytest.mark.parametrize(
    ("problem", "iota_idx", "bound"),
    [
        (problems.GeometricalProblem(), 2, 0.3),
        (problems.SimpleToBuildQIStellarator(), 1, 0.25),
        (problems.MHDStableQIStellarator(), 1, 0.25),
    ],
)
@pytest.mark.parametrize("magnitude_factor", [0.5, 1.0, 1.5])
def test_optimizer_iota_constraints(
    monkeypatch: pytest.MonkeyPatch,
    problem: problems.SingleObjectiveProblem | problems.MHDStableQIStellarator,
    iota_idx: int,
    bound: float,
    magnitude_factor: float,
) -> None:
    boundary = surface_rz_fourier.SurfaceRZFourier(
        r_cos=np.array([[1.0], [0.3]]), z_sin=np.array([[0.0], [0.3]])
    )
    settings = forward_model.ConstellarationSettings()
    expected = bound * (1.0 - magnitude_factor)
    for sign in (-1, 1):
        metrics = _get_test_metrics().model_copy(
            update={
                "edge_rotational_transform_over_n_field_periods": (
                    sign * bound * magnitude_factor
                )
            }
        )
        constraints = scipy_minimize_runner.constraints_fun(
            x=jnp.zeros(1),
            forward_model=lambda _: metrics,
            problem=problem,
            aspect_ratio_upper_bound=6.0,
        )
        assert float(constraints[iota_idx]) == pytest.approx(expected, abs=1e-7)

        def evaluate_metrics(boundary, settings, ideal_mhd_parameters):  # noqa: ARG001
            return metrics

        monkeypatch.setattr(forward_model, "forward_model", evaluate_metrics)
        (_, constraints), _ = augmented_lagrangian_runner.objective_constraints(
            x=jnp.zeros(1),
            scale=jnp.ones(1),
            problem=problem,
            unravel_and_unmask_fn=lambda _: problems.Design(boundary=boundary),
            settings=settings,
        )
        assert float(constraints[iota_idx]) == pytest.approx(expected, abs=1e-7)


@pytest.fixture
def equivalent_boundaries() -> list[surface_rz_fourier.SurfaceRZFourier]:
    boundary = surface_rz_fourier.SurfaceRZFourier(
        r_cos=np.array([[0.0, 2.0, 0.125], [0.0, 0.5, 0.0]]),
        z_sin=np.array([[0.0, 0.0, -0.0625], [0.0, 0.25, 0.0]]),
        n_field_periods=3,
    )
    sign = np.where(boundary.toroidal_modes % 2, -1, 1)
    shifted = boundary.model_copy(
        update=dict(r_cos=boundary.r_cos * sign, z_sin=boundary.z_sin * sign)
    )
    return [boundary, shifted]


@pytest.mark.parametrize(
    "problem",
    [
        problems.GeometricalProblem(),
        problems.SimpleToBuildQIStellarator(),
        problems.MHDStableQIStellarator(),
        problems.MHDStableQIStellaratorMedium(),
        problems.MHDStableQIStellaratorLoose(),
        problems.MaximumBetaQIStellarator(),
        problems.SimpleToBuildFiniteBetaQIStellarator(),
    ],
)
def test_evaluators_standardize_equivalent_boundaries(
    monkeypatch, equivalent_boundaries, problem
) -> None:
    metrics = _get_test_metrics().model_copy(
        update=dict(
            normalized_mercier_profile=(0.01,),
            mean_nemov_gamma_c=0.005,
            volume_averaged_beta=0.03,
            beta_peaking_factor=3.0,
        )
    )
    model = mock.Mock(return_value=metrics)
    monkeypatch.setattr(forward_model, "forward_model", model)
    profile = pressure_profile.IntegratedBernsteinProfile(
        axis_pressure=1000, gradient_logits=(1, 2, 3)
    )
    before = [boundary.model_dump_json() for boundary in equivalent_boundaries]
    results = []
    for boundary in equivalent_boundaries:
        if isinstance(
            problem,
            (
                problems.MaximumBetaQIStellarator,
                problems.SimpleToBuildFiniteBetaQIStellarator,
            ),
        ):
            candidate = problems.Design(boundary=boundary, pressure=profile)
            results.append(problem.evaluate(candidate))
            assert candidate.boundary is boundary
            assert candidate.pressure is profile
        elif isinstance(problem, problems.MHDStableQIStellarator):
            results.append(problem.evaluate([boundary]))
        else:
            results.append(problem.evaluate(boundary))
    assert results[0] == results[1]
    expected = equivalent_boundaries[0]
    expected_mhd = ideal_mhd_parameters_utils.design_to_ideal_mhd_parameters(
        problems.Design(boundary=expected, pressure=profile)
    )
    assert model.call_count == 2
    for call in model.call_args_list:
        assert call.kwargs["settings"].magnetic_mirror_temperature == 0.0
        actual = call.args[0] if call.args else call.kwargs["boundary"]
        np.testing.assert_array_equal(actual.r_cos, expected.r_cos)
        np.testing.assert_array_equal(actual.z_sin, expected.z_sin)
        if "ideal_mhd_parameters" in call.kwargs:
            assert call.kwargs["ideal_mhd_parameters"] == expected_mhd
    assert [boundary.model_dump_json() for boundary in equivalent_boundaries] == before


@pytest.mark.parametrize(
    "score",
    [
        mhd_stable_qi_scoring.score_boundaries_performance,
        mhd_stable_qi_scoring.score_boundaries_diversity,
    ],
)
def test_scoring_helpers_standardize_boundaries(
    monkeypatch, equivalent_boundaries, score
) -> None:
    model = mock.Mock(return_value=_get_test_metrics())
    monkeypatch.setattr(forward_model, "forward_model", model)
    results = [score([boundary], "tight") for boundary in equivalent_boundaries]
    assert results[0] == results[1]
    assert model.call_count == 2
    for call in model.call_args_list:
        assert call.kwargs["settings"].magnetic_mirror_temperature == 0.0
        actual = call.kwargs["boundary"]
        np.testing.assert_array_equal(actual.r_cos, equivalent_boundaries[0].r_cos)
        np.testing.assert_array_equal(actual.z_sin, equivalent_boundaries[0].z_sin)


def test_forward_model_preserves_boundary_coordinates(
    monkeypatch, equivalent_boundaries
) -> None:
    solve = mock.Mock()
    monkeypatch.setattr(vmec_utils, "run_vmec", solve)
    monkeypatch.setattr(
        forward_model,
        "metrics_from_equilibrium",
        mock.Mock(return_value=_get_test_metrics()),
    )
    for boundary in equivalent_boundaries:
        forward_model.forward_model(boundary)
        assert solve.call_args.kwargs["boundary"] is boundary
