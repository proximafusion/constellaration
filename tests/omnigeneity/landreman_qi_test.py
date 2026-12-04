import jax
import jax.numpy as jnp
import numpy as np
import pytest

from constellaration.omnigeneity import landreman_qi

jax.config.update("jax_enable_x64", True)

_MACHINE_PRECISION = float(np.finfo(float).eps)
_N_FIELD_PERIODS = 5


def _mirror_spectrum(iota: float) -> landreman_qi.BoozerSurfaceSpectrum:
    """`|B| = 1 + 0.1 cos(5 phi)`: the flat Landreman field (`D = pi - eta`, `s = 0`)
    between 0.9 and 1.1, for which `n_fp phi = eta` and `|B| = 1 + 0.1 cos(eta)`."""
    return landreman_qi.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 0]),
        xn_b=np.array([0, _N_FIELD_PERIODS]),
        bmnc_b=np.array([1.0, 0.1]),
        iota=iota,
    )


def _field(
    d_modes: list[float], s_modes: list[list[float]]
) -> landreman_qi.LandremanQIField:
    return landreman_qi.LandremanQIField(
        n_field_periods=_N_FIELD_PERIODS,
        D_modes=np.array(d_modes),
        s_modes=np.array(s_modes),
        b_min=0.9,
        b_max=1.1,
    )


@pytest.fixture(scope="module")
def generic_spectrum() -> landreman_qi.BoozerSurfaceSpectrum:
    """The mirror with a helical (1, 5) and (1, -5) sideband and a second toroidal
    harmonic: not QI, so its distance is positive and every residual entry active."""
    return landreman_qi.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 0, 1, 1, 0]),
        xn_b=np.array([0, 5, 5, -5, 10]),
        bmnc_b=np.array([1.0, 0.11, 0.03, -0.012, 0.015]),
        iota=0.87,
    )


@pytest.fixture(scope="module")
def generic_solution(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
) -> landreman_qi.LandremanQISolution:
    return landreman_qi.solve_landreman_qi_field(
        _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]]),
        generic_spectrum,
        landreman_qi.LandremanQISettings(gtol=1e-12, max_residual_evaluations=2000),
    )


def test_the_flat_field_matches_the_mirror_spectrum_exactly() -> None:
    spectrum = _mirror_spectrum(iota=0.87)
    residuals = landreman_qi.landreman_qi_residuals(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        0.9,
        1.1,
        solved_field=_field([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]),
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=landreman_qi.LandremanQISettings(),
    )
    np.testing.assert_allclose(
        residuals.mismatch, 0.0, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )


def _shifted_by_half_a_period(
    spectrum: landreman_qi.BoozerSurfaceSpectrum,
) -> landreman_qi.BoozerSurfaceSpectrum:
    """`phi -> phi + pi / n_fp` multiplies each mode by `(-1)^(n / n_fp)`: the same
    field with its maximum on the other symmetry plane."""
    return spectrum.model_copy(
        update={
            "bmnc_b": spectrum.bmnc_b * (-1.0) ** (spectrum.xn_b // _N_FIELD_PERIODS)
        }
    )


def test_the_flat_field_on_the_other_plane_matches_the_shifted_mirror_exactly() -> None:
    spectrum = _shifted_by_half_a_period(_mirror_spectrum(iota=0.87))
    residuals = landreman_qi.landreman_qi_residuals(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        0.9,
        1.1,
        solved_field=_field([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]).model_copy(
            update={"maximum_at_half_period": True}
        ),
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=landreman_qi.LandremanQISettings(),
    )
    np.testing.assert_allclose(
        residuals.mismatch, 0.0, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )


def test_the_solve_recovers_the_mirror_field_from_a_perturbed_shape() -> None:
    solution = landreman_qi.solve_landreman_qi_field(
        _field([0.08, -0.05], [[0.04, -0.02], [0.03, 0.01]]),
        _mirror_spectrum(iota=0.87),
        # Without the hinge, whose softplus is positive at the flat field too, the flat
        # field is the exact minimizer.
        landreman_qi.LandremanQISettings(
            mapping_jacobian_weight=0.0, gtol=1e-12, max_residual_evaluations=2000
        ),
    )
    assert solution.status == 1
    assert solution.distance < 1e-20
    np.testing.assert_allclose(solution.field.D_modes, 0.0, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(solution.field.s_modes, 0.0, rtol=0.0, atol=1e-9)


def test_the_danskin_gradient_matches_finite_differences_of_the_resolved_distance(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
    generic_solution: landreman_qi.LandremanQISolution,
) -> None:
    # gtol 1e-12 lies below what the cost's roundoff resolves, so the solve stops on
    # ftol; stationarity is what Danskin's gradient needs.
    assert generic_solution.stationarity < 1e-10
    assert generic_solution.distance > 1e-5
    settings = landreman_qi.LandremanQISettings(
        gtol=1e-12, max_residual_evaluations=2000, presolve_max_iterations=0
    )
    field = generic_solution.field
    parameters = jnp.concatenate(
        [
            jnp.asarray(generic_spectrum.bmnc_b),
            jnp.array([generic_spectrum.iota, 0.9, 1.1]),
        ]
    )
    n_modes = generic_spectrum.bmnc_b.size

    danskin = jax.grad(
        lambda p: landreman_qi.landreman_qi_distance(
            p[:n_modes],
            p[n_modes],
            p[n_modes + 1],
            p[n_modes + 2],
            solved_field=field,
            xm_b=generic_spectrum.xm_b,
            xn_b=generic_spectrum.xn_b,
            settings=settings,
        )
    )(parameters)

    def resolved_distance(p: np.ndarray) -> float:
        return landreman_qi.solve_landreman_qi_field(
            field.model_copy(
                update={"b_min": float(p[n_modes + 1]), "b_max": float(p[n_modes + 2])}
            ),
            generic_spectrum.model_copy(
                update={"bmnc_b": p[:n_modes], "iota": float(p[n_modes])}
            ),
            settings,
        ).distance

    step = 1e-6
    finite_differences = np.array(
        [
            (
                resolved_distance(np.asarray(parameters) + step * unit)
                - resolved_distance(np.asarray(parameters) - step * unit)
            )
            / (2 * step)
            for unit in np.eye(parameters.size)
        ]
    )
    np.testing.assert_allclose(danskin, finite_differences, rtol=1e-5, atol=1e-10)


def _compiled_cache_sizes() -> list[int]:
    return [
        function._cache_size()  # pyright: ignore[reportAttributeAccessIssue]
        for function in (
            landreman_qi._compiled_residuals,
            landreman_qi._compiled_jacobian,
            landreman_qi._compiled_merit,
        )
    ]


def test_solves_of_one_resolution_compile_once(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
) -> None:
    settings = landreman_qi.LandremanQISettings()
    field = _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]])
    landreman_qi.solve_landreman_qi_field(field, generic_spectrum, settings)
    compiled = _compiled_cache_sizes()
    landreman_qi.solve_landreman_qi_field(
        field.model_copy(update={"b_min": 0.85}),
        generic_spectrum.model_copy(
            update={"bmnc_b": 1.1 * generic_spectrum.bmnc_b, "iota": 0.61}
        ),
        settings,
    )
    assert _compiled_cache_sizes() == compiled


@pytest.fixture(scope="module")
def evaluated(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
) -> landreman_qi.LandremanQISolution:
    evaluation = landreman_qi.evaluate_landreman_qi_distance(
        generic_spectrum, _N_FIELD_PERIODS, landreman_qi.LandremanQIEvaluationSettings()
    )
    for run in evaluation.seed_runs:
        assert run.status != 0
        # On the other plane no field fits better than a constant one.
        assert run.flat_target == (
            run.maximum_at_half_period
            != evaluation.solution.field.maximum_at_half_period
        )
    return evaluation.solution


def test_the_danskin_gradient_is_exact_on_the_flat_target_bound(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
) -> None:
    # The wrong plane, held fixed as in an optimization, ends on v = 0; the bound does
    # not move with the spectrum, so the envelope's gradient needs no bound term.
    settings = landreman_qi.LandremanQISettings(
        gtol=1e-12, max_residual_evaluations=2000
    )
    field = _field([0.02, -0.01], [[0.0, 0.0]]).model_copy(
        update={"maximum_at_half_period": True}
    )
    solution = landreman_qi.solve_landreman_qi_field(
        field, generic_spectrum, settings, solve_extrema=True
    )
    assert solution.field.b_max - solution.field.b_min < 1e-8
    assert solution.stationarity < 1e-9
    danskin = jax.grad(landreman_qi.landreman_qi_distance)(
        jnp.asarray(generic_spectrum.bmnc_b),
        generic_spectrum.iota,
        solution.field.b_min,
        solution.field.b_max,
        solved_field=solution.field,
        xm_b=generic_spectrum.xm_b,
        xn_b=generic_spectrum.xn_b,
        settings=settings,
    )
    warm = settings.model_copy(update={"presolve_max_iterations": 0})

    def resolved_distance(bmnc_b: np.ndarray) -> float:
        return landreman_qi.solve_landreman_qi_field(
            solution.field,
            generic_spectrum.model_copy(update={"bmnc_b": bmnc_b}),
            warm,
            solve_extrema=True,
        ).distance

    step = 1e-6
    finite_differences = np.array(
        [
            (
                resolved_distance(generic_spectrum.bmnc_b + step * unit)
                - resolved_distance(generic_spectrum.bmnc_b - step * unit)
            )
            / (2 * step)
            for unit in np.eye(generic_spectrum.bmnc_b.size)
        ]
    )
    np.testing.assert_allclose(danskin, finite_differences, rtol=1e-5, atol=1e-10)


def test_joint_residual_is_linear_in_amplitude_near_the_upper_bound() -> None:
    spectrum = _mirror_spectrum(iota=0.87)
    settings = landreman_qi.LandremanQISettings()
    data = tuple(
        jnp.asarray(value)
        for value in (
            spectrum.bmnc_b,
            spectrum.iota,
            1.0,
            0.1,
            spectrum.xm_b,
            spectrum.xn_b,
        )
    )
    variables = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, np.nextafter(1.0, 0.0)])
    jacobian = landreman_qi._compiled_free_extrema_jacobian(
        variables,
        data,
        n_field_periods=_N_FIELD_PERIODS,
        n_toroidal_harmonics=1,
        n_d_modes=2,
        s_modes_shape=(1, 2),
        settings=settings,
    )
    weights = np.outer(
        landreman_qi._trapezoid_weights(settings.n_alpha),
        landreman_qi._trapezoid_weights(settings.n_eta),
    )
    expected = -np.sqrt(weights / weights.sum()) * np.cos(
        np.linspace(0.0, np.pi, settings.n_eta)
    )
    np.testing.assert_allclose(
        jacobian[: expected.size, -1],
        expected.ravel(),
        rtol=0.0,
        atol=8 * _MACHINE_PRECISION,
    )


def test_flat_target_diagnostic_with_zero_bound_multiplier() -> None:
    spectrum = landreman_qi.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 1]),
        xn_b=np.array([0, 0]),
        bmnc_b=np.array([1.0, 0.1]),
        iota=0.87,
    )
    evaluation = landreman_qi.evaluate_landreman_qi_distance(
        spectrum, _N_FIELD_PERIODS, landreman_qi.LandremanQIEvaluationSettings()
    )
    # There is no toroidal variation, so the exact amplitude is zero at every shape.
    assert all(run.flat_target for run in evaluation.seed_runs)
    field = evaluation.solution.field
    np.testing.assert_allclose(
        evaluation.solution.relative_amplitude,
        (field.b_max - field.b_min) / (field.b_max + field.b_min),
        rtol=0.0,
        atol=_MACHINE_PRECISION,
    )


def test_a_capped_fit_is_continued_from_its_last_iterate(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
) -> None:
    field = _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]])
    settings = landreman_qi.LandremanQISettings(
        presolve_max_iterations=0, max_residual_evaluations=2
    )
    capped = landreman_qi.solve_landreman_qi_field(
        field,
        generic_spectrum,
        settings.model_copy(update={"max_refinement_evaluations": 0}),
        solve_extrema=True,
    )
    continued = landreman_qi.solve_landreman_qi_field(
        field, generic_spectrum, settings, solve_extrema=True
    )
    assert not capped.converged
    assert continued.converged
    assert continued.orientation_preserved
    assert continued.residual_evaluations == (
        capped.residual_evaluations + continued.refinement_evaluations
    )
    assert continued.distance < capped.distance


def test_mapping_hinge_detects_a_fold_between_fit_nodes() -> None:
    spectrum = _mirror_spectrum(iota=0.0)
    s_modes = np.zeros((3, 11))
    # sin(4 alpha) + sin(11 alpha) vanishes on the 15 unique fit angles.
    s_modes[0, [3, 10]] = 2.0
    field = _field([0.0] * 11, s_modes.tolist())
    settings = landreman_qi.LandremanQISettings(
        n_alpha=16,
        n_eta=32,
        presolve_max_iterations=0,
        max_residual_evaluations=1,
        max_refinement_evaluations=0,
    )
    solution = landreman_qi.solve_landreman_qi_field(field, spectrum, settings)
    np.testing.assert_allclose(solution.mismatch, 0.0, atol=1e-14, rtol=0.0)
    assert solution.minimum_mapping_jacobian < -0.9
    assert not solution.orientation_preserved
    assert solution.distance > 0.1


def test_the_evaluated_distance_is_stationary_in_the_extrema_below_the_grids(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
    evaluated: landreman_qi.LandremanQISolution,
) -> None:
    field_strength = landreman_qi.boozer_field_strength(
        generic_spectrum, _N_FIELD_PERIODS, 64
    )
    at_grid_extrema = landreman_qi.solve_landreman_qi_field(
        evaluated.field.model_copy(
            update={
                "b_min": float(field_strength.min()),
                "b_max": float(field_strength.max()),
            }
        ),
        generic_spectrum,
        landreman_qi.LandremanQISettings(),
    )
    assert evaluated.distance < at_grid_extrema.distance
    extrema_gradient = jax.grad(landreman_qi.landreman_qi_distance, argnums=(2, 3))(
        jnp.asarray(generic_spectrum.bmnc_b),
        generic_spectrum.iota,
        evaluated.field.b_min,
        evaluated.field.b_max,
        solved_field=evaluated.field,
        xm_b=generic_spectrum.xm_b,
        xn_b=generic_spectrum.xn_b,
        settings=landreman_qi.LandremanQISettings(),
    )
    # Danskin's gradient is exact to the shape solve's stationarity, held to its gtol.
    np.testing.assert_allclose(
        extrema_gradient,
        [0.0, 0.0],
        rtol=0.0,
        atol=landreman_qi.LandremanQISettings().gtol,
    )


def test_the_evaluated_distance_does_not_depend_on_the_field_strength_unit(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
    evaluated: landreman_qi.LandremanQISolution,
) -> None:
    # Doubling |B| is exact in floating point, and the mismatch is relative to |B|.
    doubled = landreman_qi.evaluate_landreman_qi_distance(
        generic_spectrum.model_copy(update={"bmnc_b": 2.0 * generic_spectrum.bmnc_b}),
        _N_FIELD_PERIODS,
        landreman_qi.LandremanQIEvaluationSettings(),
    ).solution
    np.testing.assert_allclose(
        doubled.distance, evaluated.distance, rtol=1e-6, atol=0.0
    )
    np.testing.assert_allclose(
        [doubled.field.b_min, doubled.field.b_max],
        [2.0 * evaluated.field.b_min, 2.0 * evaluated.field.b_max],
        rtol=1e-6,
        atol=0.0,
    )


def test_the_evaluated_distance_does_not_depend_on_the_plane_of_the_maximum(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
    evaluated: landreman_qi.LandremanQISolution,
) -> None:
    shifted = landreman_qi.evaluate_landreman_qi_distance(
        _shifted_by_half_a_period(generic_spectrum),
        _N_FIELD_PERIODS,
        landreman_qi.LandremanQIEvaluationSettings(),
    ).solution
    assert (
        shifted.field.maximum_at_half_period != evaluated.field.maximum_at_half_period
    )
    np.testing.assert_allclose(
        shifted.distance, evaluated.distance, rtol=1e-6, atol=0.0
    )


@pytest.mark.parametrize("n_field_periods", [1, 5, 10])
def test_the_hinge_leaves_the_flat_field_free_for_every_field_period(
    n_field_periods: int,
) -> None:
    spectrum = landreman_qi.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 0]),
        xn_b=np.array([0, n_field_periods]),
        bmnc_b=np.array([1.0, 0.1]),
        iota=0.87,
    )
    distance = landreman_qi.landreman_qi_distance(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        0.9,
        1.1,
        solved_field=_field([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]).model_copy(
            update={"n_field_periods": n_field_periods}
        ),
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=landreman_qi.LandremanQISettings(n_alpha=16, n_eta=32),
    )
    assert distance < 1e-20


def test_both_planes_share_the_compiled_solve(
    generic_spectrum: landreman_qi.BoozerSurfaceSpectrum,
) -> None:
    settings = landreman_qi.LandremanQISettings()
    field = _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]])
    landreman_qi.solve_landreman_qi_field(field, generic_spectrum, settings)
    compiled = _compiled_cache_sizes()
    landreman_qi.solve_landreman_qi_field(
        field.model_copy(update={"maximum_at_half_period": True}),
        generic_spectrum,
        settings,
    )
    assert _compiled_cache_sizes() == compiled
