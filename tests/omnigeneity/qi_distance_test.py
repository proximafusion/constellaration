import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize

from constellaration.omnigeneity import _qi_maps, omnigenity_field, qi_distance

jax.config.update("jax_enable_x64", True)

_MACHINE_PRECISION = float(np.finfo(float).eps)
_N_FIELD_PERIODS = 5
_LANDREMAN_SOLVE = qi_distance.QIDistanceSettings(
    solver="trf", jacobian_penalty="squared_softplus"
)
_LANDREMAN_EVALUATION = qi_distance.QIDistanceEvaluationSettings(
    parameterization="landreman", solve=_LANDREMAN_SOLVE
)


def _mirror_spectrum(iota: float) -> qi_distance.BoozerSurfaceSpectrum:
    """`|B| = 1 + 0.1 cos(5 phi)`: the flat Landreman field (`D = pi - eta`, `s = 0`)
    between 0.9 and 1.1, for which `n_fp phi = eta` and `|B| = 1 + 0.1 cos(eta)`."""
    return qi_distance.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 0]),
        xn_b=np.array([0, _N_FIELD_PERIODS]),
        bmnc_b=np.array([1.0, 0.1]),
        iota=iota,
    )


def _field(
    d_modes: list[float], s_modes: list[list[float]]
) -> qi_distance.LandremanQIField:
    return qi_distance.LandremanQIField(
        n_field_periods=_N_FIELD_PERIODS,
        D_modes=np.array(d_modes),
        s_modes=np.array(s_modes),
        b_min=0.9,
        b_max=1.1,
    )


@pytest.fixture(scope="module")
def generic_spectrum() -> qi_distance.BoozerSurfaceSpectrum:
    """The mirror with a helical (1, 5) and (1, -5) sideband and a second toroidal
    harmonic: not QI, so its distance is positive and every residual entry active."""
    return qi_distance.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 0, 1, 1, 0]),
        xn_b=np.array([0, 5, 5, -5, 10]),
        bmnc_b=np.array([1.0, 0.11, 0.03, -0.012, 0.015]),
        iota=0.87,
    )


@pytest.fixture(scope="module")
def generic_solution(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> qi_distance.QIDistanceSolution:
    return qi_distance.solve_qi_field(
        _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]]),
        generic_spectrum,
        _LANDREMAN_SOLVE.model_copy(
            update={"gtol": 1e-12, "max_residual_evaluations": 2000}
        ),
    )


def test_the_flat_field_matches_the_mirror_spectrum_exactly() -> None:
    spectrum = _mirror_spectrum(iota=0.87)
    residuals = qi_distance.qi_distance_residuals(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        0.9,
        1.1,
        solved_field=_field([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]),
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=qi_distance.QIDistanceSettings(),
    )
    np.testing.assert_allclose(
        residuals.mismatch, 0.0, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )


@pytest.mark.parametrize("parameterization", ["landreman", "dudt"])
@pytest.mark.parametrize(
    ("resolve_boozer_modes", "n_alpha", "mean_square"),
    [(True, 12, 0.5), (False, 6, 1.0)],
)
def test_fit_grid_can_resolve_the_poloidal_boozer_spectrum(
    parameterization: str, resolve_boozer_modes: bool, n_alpha: int, mean_square: float
) -> None:
    field: qi_distance.QIField
    if parameterization == "dudt":
        field = qi_distance.DudtQIField(
            n_field_periods=_N_FIELD_PERIODS,
            midpoint_modes=np.zeros((1, 2)),
            well_fractions=np.ones(1),
            b_min=1.0,
            b_max=1.0,
        )
    else:
        field = _field([0.0], [[0.0, 0.0]])
    amplitude = 0.15
    residuals = qi_distance.qi_distance_residuals(
        jnp.array([1.0, amplitude]),
        0.0,
        1.0,
        1.0,
        solved_field=field,
        xm_b=np.array([0, 5]),
        xn_b=np.array([0, 0]),
        settings=qi_distance.QIDistanceSettings(
            n_alpha=6, resolve_boozer_poloidal_modes=resolve_boozer_modes
        ),
    )
    # Six nodes with a shared endpoint would alias cos(5 theta) to a constant.
    assert residuals.mismatch.shape[0] == n_alpha
    np.testing.assert_allclose(
        np.sum(np.asarray(residuals.mismatch) ** 2),
        amplitude**2 * mean_square,
        rtol=0.0,
        atol=8 * _MACHINE_PRECISION,
    )


def test_mismatch_includes_the_map_jacobian() -> None:
    spectrum = _mirror_spectrum(iota=0.0)
    settings = qi_distance.QIDistanceSettings()
    d_mode = 0.25
    field = _field([d_mode], [[0.0]])
    residuals = qi_distance.qi_distance_residuals(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        field.b_min,
        field.b_max,
        solved_field=field,
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=settings,
    )
    eta = np.linspace(0.0, np.pi, settings.n_eta)
    weights = np.outer(
        qi_distance._trapezoid_weights(settings.n_alpha),
        qi_distance._trapezoid_weights(settings.n_eta),
    )
    jacobian = 1.0 - d_mode * np.cos(eta)
    field_difference = 0.1 * (np.cos(eta - d_mode * np.sin(eta)) - np.cos(eta))
    expected = np.sqrt((weights / weights.sum()) * jacobian) * field_difference
    np.testing.assert_allclose(
        residuals.mismatch, expected, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )


def _shifted_by_half_a_period(
    spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> qi_distance.BoozerSurfaceSpectrum:
    """`phi -> phi + pi / n_fp` multiplies each mode by `(-1)^(n / n_fp)`: the same
    field with its maximum on the other symmetry plane."""
    return spectrum.model_copy(
        update={
            "bmnc_b": spectrum.bmnc_b * (-1.0) ** (spectrum.xn_b // _N_FIELD_PERIODS)
        }
    )


def test_the_flat_field_on_the_other_plane_matches_the_shifted_mirror_exactly() -> None:
    spectrum = _shifted_by_half_a_period(_mirror_spectrum(iota=0.87))
    residuals = qi_distance.qi_distance_residuals(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        0.9,
        1.1,
        solved_field=_field([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]).model_copy(
            update={"maximum_at_half_period": True}
        ),
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=qi_distance.QIDistanceSettings(),
    )
    np.testing.assert_allclose(
        residuals.mismatch, 0.0, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )


def test_the_solve_recovers_the_mirror_field_from_a_perturbed_shape() -> None:
    solution = qi_distance.solve_qi_field(
        _field([0.08, -0.05], [[0.04, -0.02], [0.03, 0.01]]),
        _mirror_spectrum(iota=0.87),
        # Without the hinge, whose softplus is positive at the flat field too, the flat
        # field is the exact minimizer.
        _LANDREMAN_SOLVE.model_copy(
            update={
                "mapping_jacobian_weight": 0.0,
                "gtol": 1e-12,
                "max_residual_evaluations": 2000,
            }
        ),
    )
    assert solution.status == 1
    assert solution.distance < 1e-20
    assert isinstance(solution.field, qi_distance.LandremanQIField)
    np.testing.assert_allclose(solution.field.D_modes, 0.0, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(solution.field.s_modes, 0.0, rtol=0.0, atol=1e-9)


def test_the_danskin_gradient_matches_finite_differences_of_the_resolved_distance(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
    generic_solution: qi_distance.QIDistanceSolution,
) -> None:
    # gtol 1e-12 lies below what the cost's roundoff resolves, so the solve stops on
    # ftol; stationarity is what Danskin's gradient needs.
    assert generic_solution.stationarity < 1e-10
    assert generic_solution.distance > 1e-5
    settings = _LANDREMAN_SOLVE.model_copy(
        update={
            "gtol": 1e-12,
            "max_residual_evaluations": 2000,
            "presolve_max_iterations": 0,
        }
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
        lambda p: qi_distance.qi_distance(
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
        return qi_distance.solve_qi_field(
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
            qi_distance._compiled_residuals,
            qi_distance._compiled_jacobian,
            qi_distance._compiled_merit,
        )
    ]


def test_solves_of_one_resolution_compile_once(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = _LANDREMAN_SOLVE
    field = _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]])
    qi_distance.solve_qi_field(field, generic_spectrum, settings)
    compiled = _compiled_cache_sizes()
    qi_distance.solve_qi_field(
        field.model_copy(update={"b_min": 0.85}),
        generic_spectrum.model_copy(
            update={"bmnc_b": 1.1 * generic_spectrum.bmnc_b, "iota": 0.61}
        ),
        settings,
    )
    assert _compiled_cache_sizes() == compiled


@pytest.fixture(scope="module")
def evaluated(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> qi_distance.QIDistanceSolution:
    evaluation = qi_distance.evaluate_qi_distance(
        generic_spectrum, _N_FIELD_PERIODS, _LANDREMAN_EVALUATION
    )
    assert evaluation.solution.converged
    for run in evaluation.seed_runs:
        # On the other plane no field fits better than a constant one.
        assert run.flat_target == (
            run.maximum_at_half_period
            != evaluation.solution.field.maximum_at_half_period
        )
    return evaluation.solution


def test_the_danskin_gradient_is_exact_on_the_flat_target_bound(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    # The wrong plane, held fixed as in an optimization, ends on v = 0; the bound does
    # not move with the spectrum, so the envelope's gradient needs no bound term.
    settings = _LANDREMAN_SOLVE.model_copy(
        update={"gtol": 1e-12, "max_residual_evaluations": 2000}
    )
    field = _field([0.02, -0.01], [[0.0, 0.0]]).model_copy(
        update={"maximum_at_half_period": True}
    )
    solution = qi_distance.solve_qi_field(
        field, generic_spectrum, settings, solve_extrema=True
    )
    assert solution.field.b_max - solution.field.b_min < 1e-8
    assert solution.stationarity < 1e-9
    danskin = jax.grad(qi_distance.qi_distance)(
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
        return qi_distance.solve_qi_field(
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
    settings = qi_distance.QIDistanceSettings()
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
    jacobian = qi_distance._compiled_free_extrema_jacobian(
        variables,
        data,
        n_field_periods=_N_FIELD_PERIODS,
        n_toroidal_harmonics=1,
        n_d_modes=2,
        s_modes_shape=(1, 2),
        n_alpha=settings.n_alpha,
        settings=settings,
    )
    weights = np.outer(
        qi_distance._trapezoid_weights(settings.n_alpha),
        qi_distance._trapezoid_weights(settings.n_eta),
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
    spectrum = qi_distance.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 1]),
        xn_b=np.array([0, 0]),
        bmnc_b=np.array([1.0, 0.1]),
        iota=0.0,
    )
    field = _field([0.0], [[0.0]])
    settings = _LANDREMAN_SOLVE.model_copy(
        update={
            "presolve_max_iterations": 0,
            "max_residual_evaluations": 1,
            "max_refinement_evaluations": 0,
        }
    )
    solution = qi_distance.solve_qi_field(field, spectrum, settings, solve_extrema=True)
    # At a straight map the affine fit has v = 0 with a zero multiplier, even
    # though the initial iterate still has the amplitude from the input extrema.
    assert solution.flat_target
    field = solution.field
    np.testing.assert_allclose(
        solution.relative_amplitude,
        (field.b_max - field.b_min) / (field.b_max + field.b_min),
        rtol=0.0,
        atol=_MACHINE_PRECISION,
    )


def test_a_capped_fit_is_continued_from_its_last_iterate(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    field = _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]])
    settings = _LANDREMAN_SOLVE.model_copy(
        update={"presolve_max_iterations": 0, "max_residual_evaluations": 2}
    )
    capped = qi_distance.solve_qi_field(
        field,
        generic_spectrum,
        settings.model_copy(update={"max_refinement_evaluations": 0}),
        solve_extrema=True,
    )
    continued = qi_distance.solve_qi_field(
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
    spectrum = _mirror_spectrum(iota=0.0).model_copy(
        update={"bmnc_b": np.array([1.0, 0.0])}
    )
    # The Jacobian at eta=0 is 1 - 1.015 sin(alpha). The denser grid
    # samples the fold at alpha=pi/2, between the mismatch grid's nodes.
    field = _field([0.0], [[2.03]]).model_copy(update={"b_min": 1.0, "b_max": 1.0})
    settings = _LANDREMAN_SOLVE.model_copy(
        update={
            "presolve_max_iterations": 0,
            "max_residual_evaluations": 1,
            "max_refinement_evaluations": 0,
        }
    )
    fit_grid_jacobian = qi_distance._mapping_jacobian(
        jnp.asarray(field.D_modes),
        jnp.asarray(field.s_modes),
        0.0,
        n_alpha=settings.n_alpha,
        n_eta=settings.n_eta,
    )
    assert float(fit_grid_jacobian.min()) > 0.0
    solution = qi_distance.solve_qi_field(field, spectrum, settings)
    np.testing.assert_allclose(solution.mismatch, 0.0, atol=1e-14, rtol=0.0)
    assert solution.minimum_mapping_jacobian < -0.01
    assert not solution.orientation_preserved
    assert solution.distance > 0.0


def test_bounded_maps_give_the_jacobian_of_the_integrated_slope() -> None:
    q = jnp.linspace(0.0, 1.0, 143)
    alpha = jnp.linspace(-jnp.pi, jnp.pi, 37)
    d_modes = jnp.array([0.45, -0.5, 0.23])
    midpoint = jnp.array([[2.0, -0.4, 0.3], [0.1, 0.8, -0.5]])
    margin = 0.05

    def landreman(level: jax.Array) -> _qi_maps.Branch:
        return _qi_maps.bounded_landreman_branch(
            level, alpha, d_modes, midpoint, margin
        )

    def dudt(level: jax.Array) -> _qi_maps.Branch:
        branch = _qi_maps.dudt_map(2.0 * level - 1.0, alpha, midpoint, 1.0 - margin)
        return _qi_maps.Branch(branch.x * 0.5, branch.jacobian)

    for mapping in (landreman, dudt):
        branch, derivative = jax.jvp(mapping, (q,), (jnp.ones_like(q),))
        assert float(branch.jacobian.min()) >= margin - 8 * _MACHINE_PRECISION
        np.testing.assert_allclose(
            branch.x[:, 0], 0.0, rtol=0.0, atol=8 * _MACHINE_PRECISION
        )
        np.testing.assert_allclose(
            branch.x[:, -1] + branch.x[::-1, -1],
            2 * np.pi,
            rtol=0.0,
            atol=32 * _MACHINE_PRECISION,
        )
        np.testing.assert_allclose(
            derivative.x / np.pi,
            branch.jacobian,
            rtol=0.0,
            atol=32 * _MACHINE_PRECISION,
        )


def test_dudt_residual_matches_centered_v1_field(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    spectrum = generic_spectrum
    settings = qi_distance.QIDistanceSettings()
    midpoint_modes = np.array([[0.08, -0.21], [-0.06, 0.04]])
    x_lmn = np.zeros((1, 3, 5))
    x_lmn[0, 1:, :2] = midpoint_modes[:, ::-1]
    x_lmn[0, 0, :2] = x_lmn[0, 2, :2]
    knots = np.array([0.71, 0.71, 0.71, 0.98, 1.24, 1.39])
    original = omnigenity_field.OmnigenousField(
        n_field_periods=_N_FIELD_PERIODS,
        torodial_winding=_N_FIELD_PERIODS,
        x_lmn=x_lmn,
        modB_spline_knot_coefficients=knots[None, :],
    )
    field = qi_distance.DudtQIField(
        n_field_periods=_N_FIELD_PERIODS,
        midpoint_modes=midpoint_modes,
        well_fractions=np.diff(knots) / (knots[-1] - knots[0]),
        b_min=float(knots[0]),
        b_max=float(knots[-1]),
    )
    alpha = jnp.linspace(0.0, 2.0 * jnp.pi, settings.n_alpha) / _N_FIELD_PERIODS
    eta = jnp.linspace(-jnp.pi / 2.0, jnp.pi / 2.0, 2 * settings.n_eta - 1)
    rho = jnp.array([1.0])

    def original_map(level: jax.Array) -> jax.Array:
        return omnigenity_field._evaluate_h(original, rho, level, alpha)[0]

    h, dh_deta = jax.jvp(original_map, (eta,), (jnp.ones_like(eta),))
    phi = h / _N_FIELD_PERIODS
    theta = _N_FIELD_PERIODS * alpha[:, None] + spectrum.iota * (
        phi - jnp.pi / _N_FIELD_PERIODS
    )
    phase = theta[..., None] * spectrum.xm_b - phi[..., None] * spectrum.xn_b
    actual = jnp.cos(phase) @ spectrum.bmnc_b
    target = omnigenity_field._compute_magnetic_well_at_rho_eta(original, rho, eta)
    full_residual = (actual - target) / np.mean(knots[[0, -1]]) * np.sqrt(dh_deta / 2.0)
    np.testing.assert_allclose(
        full_residual, full_residual[::-1, ::-1], rtol=0.0, atol=32 * _MACHINE_PRECISION
    )
    weights = np.ones((settings.n_alpha, settings.n_eta))
    weights[[0, -1], :] *= 0.5
    weights[:, [0, -1]] *= 0.5
    expected = full_residual[:, : settings.n_eta] * np.sqrt(weights / weights.sum())
    actual_residual = qi_distance.qi_distance_residuals(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        field.b_min,
        field.b_max,
        solved_field=field,
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=settings,
    )
    np.testing.assert_allclose(
        actual_residual.mismatch, expected, rtol=0.0, atol=32 * _MACHINE_PRECISION
    )
    profile_jacobian = jax.jacfwd(_qi_maps.dudt_well_profile, argnums=1)(
        jnp.abs(eta) / (jnp.pi / 2.0), jnp.asarray(np.diff(knots))
    )
    assert np.isfinite(profile_jacobian).all()


@pytest.mark.parametrize(
    ("parameterization", "treatment"),
    [
        ("landreman", "by_construction"),
        ("dudt", "constraint"),
        ("dudt", "squared_softplus"),
        ("dudt", "by_construction"),
    ],
)
def test_evaluate_selected_family_and_orientation(
    parameterization: str,
    treatment: str,
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceEvaluationSettings.model_validate(
        {
            "parameterization": parameterization,
            "seed_d_modes": ((0.02, -0.01),),
            "dudt_midpoint_seeds": ((0.02, -0.01),),
            "solve": {
                "solver": "slsqp" if parameterization == "dudt" else "trf",
                "jacobian_penalty": treatment,
                "max_refinement_evaluations": 0,
            },
        }
    )
    spectrum = generic_spectrum
    evaluated = qi_distance.evaluate_qi_distance(spectrum, _N_FIELD_PERIODS, settings)
    solution = evaluated.solution
    assert len(evaluated.seed_runs) == 2
    assert solution.converged
    assert solution.orientation_preserved
    assert solution.field.bounded == (treatment == "by_construction")
    assert (solution.hinge is None) == (treatment != "squared_softplus")
    if parameterization == "dudt":
        assert isinstance(solution.field, qi_distance.DudtQIField)
        assert np.min(solution.field.well_fractions) >= 0.0
        np.testing.assert_allclose(
            solution.field.well_fractions.sum(),
            1.0,
            rtol=0.0,
            atol=8 * _MACHINE_PRECISION,
        )
    score = qi_distance.qi_distance(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        solution.field.b_min,
        solution.field.b_max,
        solved_field=solution.field,
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=settings.solve,
        constraint_multipliers=solution.constraint_multipliers,
    )
    np.testing.assert_allclose(
        score, solution.distance, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )


@pytest.mark.parametrize(
    ("maximum_plane", "expected"),
    [("period_start", [False]), ("half_period", [True]), ("both", [False, True])],
)
def test_evaluation_fits_only_the_selected_planes_of_the_maximum(
    maximum_plane: str,
    expected: list[bool],
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceEvaluationSettings.model_validate(
        {
            "dudt_midpoint_seeds": ((0.02, -0.01), (-0.01, 0.02)),
            "maximum_plane": maximum_plane,
            "solve": {"max_refinement_evaluations": 0},
        }
    )
    evaluated = qi_distance.evaluate_qi_distance(
        generic_spectrum, _N_FIELD_PERIODS, settings
    )
    assert [run.maximum_at_half_period for run in evaluated.seed_runs] == [
        plane for plane in expected for _ in range(2)
    ]
    assert evaluated.solution.field.maximum_at_half_period in expected


def test_default_qi_distance_uses_sampled_dudt(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceEvaluationSettings(
        dudt_midpoint_seeds=((0.02, -0.01),)
    )
    assert settings.solve.solver == "slsqp"
    assert settings.solve.jacobian_penalty == "constraint"
    assert not settings.solve.resolve_boozer_poloidal_modes
    result = qi_distance.evaluate_qi_distance(
        generic_spectrum, _N_FIELD_PERIODS, settings
    )
    assert isinstance(result.solution.field, qi_distance.DudtQIField)
    assert not result.solution.field.bounded
    assert result.solution.converged
    assert result.solution.orientation_preserved


def test_evaluate_prefers_the_best_converged_orientation_preserving_seed(
    monkeypatch: pytest.MonkeyPatch,
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    best = qi_distance.QIDistanceSolution(
        field=_field([0.02], [[0.01]]),
        distance=0.002,
        mismatch=np.zeros((8, 9)),
        hinge=np.empty((0, 0)),
        relative_amplitude=0.1,
        flat_target=False,
        stationarity=1e-8,
        presolve_iterations=0,
        residual_evaluations=20,
        refinement_evaluations=0,
        minimum_mapping_jacobian=0.5,
        status=1,
    )
    solutions = iter(
        (
            best.model_copy(update={"distance": 0.001, "status": 0}),
            best.model_copy(
                update={"distance": 0.0005, "minimum_mapping_jacobian": -0.1}
            ),
            best.model_copy(update={"distance": 0.003}),
            best,
        )
    )

    def solve(*_args: object, **_kwargs: object) -> qi_distance.QIDistanceSolution:
        return next(solutions)

    monkeypatch.setattr(qi_distance, "solve_qi_field", solve)
    evaluation = qi_distance.evaluate_qi_distance(
        generic_spectrum,
        _N_FIELD_PERIODS,
        _LANDREMAN_EVALUATION.model_copy(update={"seed_d_modes": ((0.01,), (-0.01,))}),
    )
    assert evaluation.solution is best
    assert len(evaluation.seed_runs) == 4


def test_slsqp_scaling_preserves_the_physical_bounds_and_residuals() -> None:
    jacobian = np.diag([0.02, 5.0, 0.1])
    target = np.array([1.0, 2.0, 0.3])

    def residual(variables: np.ndarray) -> np.ndarray:
        return jacobian @ variables - target

    def residual_jacobian(_variables: np.ndarray) -> np.ndarray:
        return jacobian

    solution = qi_distance._minimize_residuals(
        residual,
        np.array([10.0, 0.7, 0.0]),
        jac=residual_jacobian,
        bounds=(np.zeros(3), np.array([40.0, np.inf, np.inf])),
        constraint=scipy.optimize.LinearConstraint([[0.0, 1.0, 0.0]], 0.6, np.inf),
        settings=qi_distance.QIDistanceSettings(),
        n_mismatch=3,
        hinge_scale=np.zeros(0),
        scale_from_jacobian=True,
        max_nfev=10,
    )
    assert solution.status == 1
    np.testing.assert_allclose(solution.x, [40.0, 0.6, 3.0], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(solution.fun, [-0.2, 1.0, 0.0], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        solution.jac, jacobian, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )
    np.testing.assert_allclose(solution.grad, [-0.004, 0.0, 0.0], rtol=0.0, atol=1e-10)


def test_dudt_envelope_gradient_with_active_midpoint_bounds(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceSettings(
        solver="slsqp", jacobian_penalty="constraint", mapping_jacobian_margin=0.9
    )
    initial = qi_distance.DudtQIField(
        n_field_periods=_N_FIELD_PERIODS,
        midpoint_modes=np.zeros((1, 2)),
        well_fractions=np.array([0.3, 0.4, 0.3]),
        b_min=0.9,
        b_max=1.1,
    )
    spectrum = generic_spectrum
    solution = qi_distance.solve_qi_field(
        initial, spectrum, settings, solve_extrema=True
    )
    assert solution.converged
    assert solution.minimum_mapping_jacobian < 0.901
    field = solution.field

    def envelope(iota: float) -> jax.Array:
        return qi_distance.qi_distance(
            jnp.asarray(spectrum.bmnc_b),
            iota,
            field.b_min,
            field.b_max,
            solved_field=field,
            xm_b=spectrum.xm_b,
            xn_b=spectrum.xn_b,
            settings=settings,
        )

    def resolve(iota: float) -> float:
        return qi_distance.solve_qi_field(
            field,
            spectrum.model_copy(update={"iota": iota}),
            settings,
            solve_extrema=True,
        ).distance

    step = 1e-4
    finite_difference = (
        resolve(spectrum.iota + step) - resolve(spectrum.iota - step)
    ) / (2 * step)
    np.testing.assert_allclose(
        jax.grad(envelope)(spectrum.iota), finite_difference, rtol=4e-4, atol=3e-8
    )


@pytest.mark.parametrize(
    ("solver", "penalty"),
    [
        ("trf", "softplus"),
        ("trust-ncg", "squared_softplus"),
        ("trust-ncg", "softplus"),
        ("slsqp", "softplus"),
    ],
)
def test_soft_penalty_and_solver_choices_fit_the_extrema(
    solver: str,
    penalty: str,
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceSettings.model_validate(
        {"solver": solver, "jacobian_penalty": penalty}
    )
    solution = qi_distance.solve_qi_field(
        _field([0.02, -0.01], [[0.0, 0.0]]),
        generic_spectrum,
        settings,
        solve_extrema=True,
    )
    assert solution.converged
    assert solution.orientation_preserved
    assert solution.stationarity < 5e-8
    assert 0.1 < solution.relative_amplitude < 0.13
    assert 4e-5 < solution.distance < 6e-5


@pytest.mark.parametrize("single_softplus", [False, True])
def test_ggn_retains_the_softplus_curvature_for_an_affine_jacobian(
    single_softplus: bool,
) -> None:
    def residual(point: jax.Array) -> jax.Array:
        softplus = jax.nn.softplus(1.0 - 2.0 * point[0])
        hinge = jnp.sqrt(2.0 * jnp.log(2.0) * softplus) if single_softplus else softplus
        return jnp.stack([point[0] - 3.0, hinge])

    derivative = jax.jacfwd(residual)
    objective = qi_distance._LeastSquaresObjective(
        lambda x: np.asarray(residual(jnp.asarray(x))),
        lambda x: np.asarray(derivative(jnp.asarray(x))),
        n_mismatch=1,
        hinge_scale=np.ones(1),
        single_softplus=single_softplus,
    )
    point = np.array([0.4])
    exact_hessian = jax.hessian(lambda x: 0.5 * jnp.sum(residual(x) ** 2))(
        jnp.asarray(point)
    )
    np.testing.assert_allclose(
        objective.hessian(point), exact_hessian, rtol=0.0, atol=16 * _MACHINE_PRECISION
    )


def test_hard_jacobian_envelope_includes_the_moving_margin(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceSettings(
        solver="slsqp", jacobian_penalty="constraint", mapping_jacobian_margin=0.9
    )
    solution = qi_distance.solve_qi_field(
        _field([0.02, -0.01], [[0.0, 0.0]]),
        generic_spectrum,
        settings,
        solve_extrema=True,
    )
    assert solution.converged
    assert solution.orientation_preserved
    assert solution.hinge is None
    assert solution.constraint_multipliers is not None
    assert np.max(solution.constraint_multipliers) > 1e-5
    field = solution.field
    spectrum = generic_spectrum

    def envelope(iota: float) -> jax.Array:
        return qi_distance.qi_distance(
            jnp.asarray(spectrum.bmnc_b),
            iota,
            field.b_min,
            field.b_max,
            solved_field=field,
            xm_b=spectrum.xm_b,
            xn_b=spectrum.xn_b,
            settings=settings,
            constraint_multipliers=solution.constraint_multipliers,
        )

    def mismatch_at_fixed_shape(iota: float) -> jax.Array:
        residual = qi_distance.qi_distance_residuals(
            jnp.asarray(spectrum.bmnc_b),
            iota,
            field.b_min,
            field.b_max,
            solved_field=field,
            xm_b=spectrum.xm_b,
            xn_b=spectrum.xn_b,
            settings=settings,
        )
        return 0.5 * jnp.sum(residual.mismatch**2)

    def resolved_distance(iota: float) -> float:
        return qi_distance.solve_qi_field(
            field,
            spectrum.model_copy(update={"iota": iota}),
            settings,
            solve_extrema=True,
        ).distance

    derivative = jax.grad(envelope)(spectrum.iota)
    partial = jax.grad(mismatch_at_fixed_shape)(spectrum.iota)
    assert abs(float(derivative - partial)) > 1e-6
    step = 1e-4
    finite_difference = (
        resolved_distance(spectrum.iota + step)
        - resolved_distance(spectrum.iota - step)
    ) / (2 * step)
    np.testing.assert_allclose(
        envelope(spectrum.iota),
        solution.distance,
        rtol=0.0,
        atol=8 * _MACHINE_PRECISION,
    )
    np.testing.assert_allclose(derivative, finite_difference, rtol=3e-4, atol=3e-8)


def test_the_evaluated_distance_is_stationary_in_the_extrema_below_the_grids(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
    evaluated: qi_distance.QIDistanceSolution,
) -> None:
    field_strength = qi_distance.boozer_field_strength(
        generic_spectrum, _N_FIELD_PERIODS, 64
    )
    at_grid_extrema = qi_distance.solve_qi_field(
        evaluated.field.model_copy(
            update={
                "b_min": float(field_strength.min()),
                "b_max": float(field_strength.max()),
            }
        ),
        generic_spectrum,
        _LANDREMAN_SOLVE,
    )
    assert evaluated.distance < at_grid_extrema.distance
    extrema_gradient = jax.grad(qi_distance.qi_distance, argnums=(2, 3))(
        jnp.asarray(generic_spectrum.bmnc_b),
        generic_spectrum.iota,
        evaluated.field.b_min,
        evaluated.field.b_max,
        solved_field=evaluated.field,
        xm_b=generic_spectrum.xm_b,
        xn_b=generic_spectrum.xn_b,
        settings=_LANDREMAN_SOLVE,
    )
    # Danskin's gradient is exact to the shape solve's stationarity, held to its gtol.
    np.testing.assert_allclose(
        extrema_gradient,
        [0.0, 0.0],
        rtol=0.0,
        atol=_LANDREMAN_SOLVE.gtol,
    )


def test_the_evaluated_distance_does_not_depend_on_the_field_strength_unit(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
    evaluated: qi_distance.QIDistanceSolution,
) -> None:
    # Doubling |B| is exact in floating point, and the mismatch is relative to |B|.
    doubled = qi_distance.evaluate_qi_distance(
        generic_spectrum.model_copy(update={"bmnc_b": 2.0 * generic_spectrum.bmnc_b}),
        _N_FIELD_PERIODS,
        _LANDREMAN_EVALUATION,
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
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
    evaluated: qi_distance.QIDistanceSolution,
) -> None:
    shifted = qi_distance.evaluate_qi_distance(
        _shifted_by_half_a_period(generic_spectrum),
        _N_FIELD_PERIODS,
        _LANDREMAN_EVALUATION,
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
    spectrum = qi_distance.BoozerSurfaceSpectrum(
        xm_b=np.array([0, 0]),
        xn_b=np.array([0, n_field_periods]),
        bmnc_b=np.array([1.0, 0.1]),
        iota=0.87,
    )
    distance = qi_distance.qi_distance(
        jnp.asarray(spectrum.bmnc_b),
        spectrum.iota,
        0.9,
        1.1,
        solved_field=_field([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]).model_copy(
            update={"n_field_periods": n_field_periods}
        ),
        xm_b=spectrum.xm_b,
        xn_b=spectrum.xn_b,
        settings=_LANDREMAN_SOLVE.model_copy(update={"n_alpha": 16, "n_eta": 32}),
    )
    assert distance < 1e-20


def test_both_planes_share_the_compiled_solve(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = _LANDREMAN_SOLVE
    field = _field([0.02, -0.01], [[0.01, 0.0], [0.0, 0.005]])
    qi_distance.solve_qi_field(field, generic_spectrum, settings)
    compiled = _compiled_cache_sizes()
    qi_distance.solve_qi_field(
        field.model_copy(update={"maximum_at_half_period": True}),
        generic_spectrum,
        settings,
    )
    assert _compiled_cache_sizes() == compiled
