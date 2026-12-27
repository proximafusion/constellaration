import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize

from constellaration.omnigeneity import _qi_maps, omnigenity_field, qi_distance

jax.config.update("jax_enable_x64", True)

_MACHINE_PRECISION = float(np.finfo(float).eps)
_N_FIELD_PERIODS = 5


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


@pytest.mark.parametrize(
    ("resolve_boozer_modes", "n_alpha", "mean_square"),
    [(True, 12, 0.5), (False, 6, 1.0)],
)
def test_fit_grid_can_resolve_the_poloidal_boozer_spectrum(
    resolve_boozer_modes: bool, n_alpha: int, mean_square: float
) -> None:
    field = qi_distance.DudtQIField(
        n_field_periods=_N_FIELD_PERIODS,
        midpoint_modes=np.zeros((1, 2)),
        well_fractions=np.ones(1),
        b_min=1.0,
        b_max=1.0,
    )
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


def test_bounded_maps_give_the_jacobian_of_the_integrated_slope() -> None:
    q = jnp.linspace(0.0, 1.0, 143)
    alpha = jnp.linspace(-jnp.pi, jnp.pi, 37)
    midpoint = jnp.array([[2.0, -0.4, 0.3], [0.1, 0.8, -0.5]])
    margin = 0.05

    def dudt(level: jax.Array) -> _qi_maps.Branch:
        branch = _qi_maps.dudt_map(2.0 * level - 1.0, alpha, midpoint, 1.0 - margin)
        return _qi_maps.Branch(branch.x * 0.5, branch.jacobian)

    branch, derivative = jax.jvp(dudt, (q,), (jnp.ones_like(q),))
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
    "treatment", ["constraint", "squared_softplus", "by_construction"]
)
def test_evaluate_fits_a_monotone_well_that_preserves_orientation(
    treatment: str,
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceEvaluationSettings.model_validate(
        {
            "midpoint_seeds": ((0.02, -0.01),),
            "midpoint_modes_shape": (1, 2),
            "well_modes": 3,
            "maximum_plane": "both",
            "solve": {
                "n_alpha": 8,
                "n_eta": 9,
                "jacobian_penalty": treatment,
                "max_residual_evaluations": 200,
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
    )
    np.testing.assert_allclose(
        score, solution.distance, rtol=0.0, atol=8 * _MACHINE_PRECISION
    )


@pytest.mark.parametrize("resolve_modes", [False, True])
def test_fitted_dudt_value_and_gradient(generic_spectrum, resolve_modes):
    spectrum = generic_spectrum
    settings = qi_distance.QIDistanceEvaluationSettings(
        solve=qi_distance.QIDistanceSettings(
            n_alpha=8, n_eta=9, resolve_boozer_poloidal_modes=resolve_modes
        ),
        midpoint_modes_shape=(1, 2),
        midpoint_seeds=((0.02, -0.01),),
        well_modes=3,
    )
    xm, xn = jnp.asarray(spectrum.xm_b), jnp.asarray(spectrum.xn_b)
    bmnc, iota = jnp.asarray(spectrum.bmnc_b), jnp.asarray(spectrum.iota)

    @jax.jit
    def objective(bmnc, iota):
        return qi_distance.fitted_qi_distance(
            bmnc, iota, xm, xn, _N_FIELD_PERIODS, settings
        )

    eager = qi_distance.evaluate_qi_distance(spectrum, _N_FIELD_PERIODS, settings)
    value, grads = jax.value_and_grad(objective, argnums=(0, 1))(bmnc, iota)
    np.testing.assert_allclose(value, eager.solution.distance, rtol=0, atol=1e-14)
    direction = jnp.linspace(-0.2, 0.2, bmnc.size)
    h = 1e-5
    finite_difference = (
        objective(bmnc + h * direction, iota + h)
        - objective(bmnc - h * direction, iota - h)
    ) / (2 * h)
    np.testing.assert_allclose(
        grads[0] @ direction + grads[1], finite_difference, rtol=1e-3, atol=1e-7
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
            "midpoint_seeds": ((0.02, -0.01), (-0.01, 0.02)),
            "midpoint_modes_shape": (1, 2),
            "well_modes": 3,
            "maximum_plane": maximum_plane,
            "solve": {
                "n_alpha": 8,
                "n_eta": 9,
                "max_residual_evaluations": 200,
                "max_refinement_evaluations": 0,
            },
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
    settings = qi_distance.QIDistanceEvaluationSettings()
    assert settings.midpoint_modes_shape == (3, 11)
    assert settings.midpoint_seeds == ((0.0, 0.02),)
    assert settings.well_modes == 12
    assert settings.maximum_plane == "period_start"
    assert (settings.solve.n_alpha, settings.solve.n_eta) == (16, 32)
    assert settings.solve.max_residual_evaluations == 1000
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
        field=qi_distance.DudtQIField(
            n_field_periods=_N_FIELD_PERIODS,
            midpoint_modes=np.array([[0.02, 0.01]]),
            well_fractions=np.ones(1),
            b_min=0.9,
            b_max=1.1,
        ),
        distance=0.002,
        mismatch=np.zeros((8, 9)),
        hinge=np.empty((0, 0)),
        relative_amplitude=0.1,
        flat_target=False,
        stationarity=1e-8,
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
        qi_distance.QIDistanceEvaluationSettings(
            midpoint_seeds=((0.01,), (-0.01,)), maximum_plane="both"
        ),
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
        max_nfev=10,
    )
    assert solution.status == 1
    np.testing.assert_allclose(solution.x, [40.0, 0.6, 3.0], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(solution.fun, [-0.2, 1.0, 0.0], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(solution.grad, [-0.004, 0.0, 0.0], rtol=0.0, atol=1e-10)


def test_dudt_envelope_gradient_with_active_midpoint_bounds(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceSettings(
        jacobian_penalty="constraint", mapping_jacobian_margin=0.9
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


def test_target_field_distance_reproduces_the_fit_at_its_solution(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum,
) -> None:
    settings = qi_distance.QIDistanceSettings(
        n_alpha=10, n_eta=12, jacobian_penalty="constraint"
    )
    initial = qi_distance.DudtQIField(
        n_field_periods=_N_FIELD_PERIODS,
        midpoint_modes=np.zeros((2, 3)),
        well_fractions=np.array([0.2, 0.5, 0.3]),
        b_min=0.85,
        b_max=1.15,
    )
    spectrum = generic_spectrum
    solution = qi_distance.solve_qi_field(
        initial, spectrum, settings, solve_extrema=True
    )
    assert solution.converged
    bmnc_b = jnp.asarray(spectrum.bmnc_b)

    def target(bmnc_b: jax.Array) -> qi_distance.QITargetFieldDistance:
        return qi_distance.target_field_distance(
            bmnc_b,
            spectrum.iota,
            field=solution.field,
            xm_b=spectrum.xm_b,
            xn_b=spectrum.xn_b,
            settings=settings,
        )

    def envelope(bmnc_b: jax.Array) -> jax.Array:
        field = solution.field
        return qi_distance.qi_distance(
            bmnc_b,
            spectrum.iota,
            field.b_min,
            field.b_max,
            solved_field=field,
            xm_b=spectrum.xm_b,
            xn_b=spectrum.xn_b,
            settings=settings,
        )

    # The solution stores the well as normalized fractions and the extrema, which
    # rebuild the solved increments only up to rounding.
    np.testing.assert_allclose(target(bmnc_b).distance, solution.distance, rtol=1e-12)
    assert float(target(bmnc_b).mapping_jacobian.min()) >= (
        settings.mapping_jacobian_margin - 1e-9
    )
    # Holding the field, the distance is the envelope's function of the spectrum.
    np.testing.assert_allclose(
        jax.grad(lambda b: target(b).distance)(bmnc_b),
        jax.grad(envelope)(bmnc_b),
        rtol=0.0,
        atol=8 * _MACHINE_PRECISION,
    )


@pytest.mark.parametrize("maximum_at_half_period", [False, True])
def test_target_field_distance_is_differentiable_in_the_field(
    generic_spectrum: qi_distance.BoozerSurfaceSpectrum, maximum_at_half_period: bool
) -> None:
    settings = qi_distance.QIDistanceSettings(n_alpha=10, n_eta=12)
    field = qi_distance.DudtQIField(
        n_field_periods=_N_FIELD_PERIODS,
        midpoint_modes=np.array([[0.11, -0.04, 0.02], [-0.03, 0.05, 0.01]]),
        well_fractions=np.array([0.2, 0.5, 0.3]),
        b_min=0.83,
        b_max=1.17,
        maximum_at_half_period=maximum_at_half_period,
    )
    spectrum = generic_spectrum

    @jax.jit
    def distance(field: qi_distance.DudtQIField) -> jax.Array:
        return qi_distance.target_field_distance(
            jnp.asarray(spectrum.bmnc_b),
            spectrum.iota,
            field=field,
            xm_b=spectrum.xm_b,
            xn_b=spectrum.xn_b,
            settings=settings,
        ).distance

    gradient = jax.grad(distance)(field)
    step = 1e-6
    for name, index in (
        ("b_min", ()),
        ("b_max", ()),
        ("midpoint_modes", (1, 0)),
        ("midpoint_modes", (0, 2)),
        ("well_fractions", (1,)),
    ):
        value = np.asarray(getattr(field, name), dtype=float)
        shifted = []
        for sign in (1.0, -1.0):
            perturbed = value.copy()
            perturbed[index] += sign * step
            shifted.append(
                float(distance(field.model_copy(update={name: perturbed[()]})))
            )
        finite_difference = (shifted[0] - shifted[1]) / (2 * step)
        np.testing.assert_allclose(
            np.asarray(getattr(gradient, name))[index],
            finite_difference,
            rtol=1e-6,
            atol=1e-10,
        )
