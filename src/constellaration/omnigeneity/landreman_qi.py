r"""Fit a flux surface's field strength to a quasi-isodynamic target from the
Landreman–Catto :math:`D(\eta)` / :math:`s(\eta, y)` family.

The mapping and field strength are given by equations (72) and (73) in Landreman and
Catto, "Omnigenity as generalized quasisymmetry," Phys. Plasmas 19, 056103 (2012),
https://doi.org/10.1063/1.3693187. The fit varies the coefficients of both functions
and may also vary the extrema
:math:`B_{min}, B_{max}` and its shape, the Fourier coefficients of :math:`D` and
:math:`s`. The QI distance of a surface's Boozer spectrum is

.. math::
    d(B_{mn}, \iota, B_{min}, B_{max})
    = \min_{\text{shape}} \tfrac12 \lVert r(\text{shape}; B_{mn}, \iota, B_{min},
    B_{max}) \rVert^2,

where the residual :math:`r` stacks the relative field mismatch on the fit grid and a
smoothed hinge on the map Jacobian on a denser grid. Evaluation compares several local
fits, and a finer grid checks the selected map's orientation.

At a unique stationary minimizer on a fixed symmetry plane, Danskin's theorem gives the
gradient as the partial gradient of :math:`\tfrac12 \lVert r \rVert^2` at the solved
shape held fixed. A switch between minima can be nonsmooth. For example:

    solution = landreman_qi.solve_landreman_qi_field(initial_field, spectrum, settings)
    # In a JAX pipeline from the boundary to the Boozer spectrum:
    distance = landreman_qi.landreman_qi_distance(
        bmnc_b, iota, b_min, b_max,
        solved_field=solution.field, xm_b=spectrum.xm_b, xn_b=spectrum.xn_b,
        settings=settings,
    )

The solve runs in SciPy outside JAX transformations. A loose BFGS presolve precedes
trust-region least squares, and the solution reports the stationarity reached.

All computations need 64-bit JAX (`jax.config.update("jax_enable_x64", True)`).
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pydantic
import scipy.optimize
from jaxtyping import Float, Int
from vmecpp import _pydantic_numpy as pydantic_numpy


class LandremanQIField(pydantic_numpy.BaseModelWithNumpy):
    r"""A stellarator-symmetric QI field of the Landreman construction on one surface.

    With :math:`\tilde\iota = \iota / n_{fp}`, field lines :math:`\alpha` and the
    field-strength label :math:`\eta \in [0, \pi]` from the maximum to the minimum:

    .. math::
        D(\eta) = \pi - \eta + \sum_{k \ge 1} D_k \sin(k\eta), \quad
        s(\eta, y) = \sum_{l, n} s_{ln} \sin((l + \tfrac12)\eta) \sin((n + 1) y),

        \theta_B = \alpha, \quad
        n_{fp} \varphi_B = \pi (1 + \sigma) - D(\eta) - s(\eta, \alpha + \tilde\iota
        D(\eta)), \quad
        |B| = B_{min} (1 + \epsilon + \epsilon \cos\eta),
        \ \epsilon = \frac{B_{max} - B_{min}}{2 B_{min}},

    with :math:`\sigma = 0` putting the maximum on the symmetry plane
    :math:`\varphi_B = 0` and the minimum on :math:`\varphi_B = \pi / n_{fp}`, and
    :math:`\sigma = 1` the other way round.
    """

    n_field_periods: int
    D_modes: Float[np.ndarray, " n_d_modes"]
    s_modes: Float[np.ndarray, "n_s_eta_modes n_s_y_modes"]
    b_min: float
    b_max: float
    maximum_at_half_period: bool = False
    """`sigma = 1`: the maximum on `phi_B = pi / n_fp`. Stellarator symmetry allows
    either plane, and no shape moves the maximum from one to the other, so a solve keeps
    the initial field's."""


class BoozerSurfaceSpectrum(pydantic_numpy.BaseModelWithNumpy):
    r"""A stellarator-symmetric field strength on one surface in Boozer angles,
    :math:`|B| = \sum_k B_k \cos(m_k \theta_B - n_k \varphi_B)`, with `booz_xform`'s
    convention that :math:`n_k` includes the number of field periods."""

    xm_b: Int[np.ndarray, " n_modes"]
    xn_b: Int[np.ndarray, " n_modes"]
    bmnc_b: Float[np.ndarray, " n_modes"]
    iota: float


class LandremanQISettings(pydantic.BaseModel, frozen=True):
    """The residual's grid and hinge, and the two stages of the solve; frozen, so that
    the compiled solve can key its cache on it."""

    n_alpha: int = 8
    """Field lines the mismatch is taken on, `alpha` in `[0, 2 pi]`."""

    n_eta: int = 9
    """Points along each field line, `eta` in `[0, pi]`, maximum to minimum."""

    mapping_jacobian_margin: float = 0.05
    """The soft penalty margin for `d (n_fp phi_B) / d eta`; the flat map has
    unit Jacobian."""

    mapping_jacobian_weight: float = 50.0
    """The weight of the squared hinge that holds the margin, relative to the
    mismatch."""

    hinge_width: float = 0.02
    """The width `w` of the hinge `w softplus((margin - J) / w)`: the Gauss-Newton
    model and Danskin's gradient need a smooth residual."""

    presolve_max_iterations: int = 1000
    """BFGS iterations on `0.5 |r|^2` before the trust region; 0 skips the presolve,
    as a re-solve from the last solved field wants."""

    presolve_gtol: float = 1e-2
    """The presolve only has to land in the trust region's basin."""

    max_residual_evaluations: int = 200
    """The first trust-region budget (`max_nfev`)."""

    max_refinement_evaluations: int = 800
    """The continuation budget for a capped fit. Zero skips the continuation."""

    gtol: float = 1e-8
    """The trust region stops once the gradient of `0.5 |r|^2` is below this in the
    max norm; Danskin's gradient is exact to it."""

    ftol: float = 1e-15
    """Relative decrease of `0.5 |r|^2` below which the trust region stops; near
    machine precision so that `gtol` decides."""

    xtol: float = 1e-15
    """Relative step below which the trust region stops; near machine precision so
    that `gtol` decides."""


class LandremanQIResiduals(NamedTuple):
    mismatch: Float[jax.Array, "n_alpha n_eta"]
    """The field-strength difference, weighted by the square root of each node's
    trapezoidal share of the grid and normalized by `(b_min + b_max) / 2`."""

    hinge: Float[jax.Array, "n_mapping_alpha n_mapping_eta"]
    """The smoothed Jacobian hinge on a denser grid, weighted by quadrature and
    scaled by the square root of `mapping_jacobian_weight`."""


class LandremanQISolution(pydantic_numpy.BaseModelWithNumpy):
    field: LandremanQIField
    """The solved shape and its fixed or fitted extrema."""

    distance: float
    """`0.5 |r|^2` at the solved shape."""

    mismatch: Float[np.ndarray, "n_alpha n_eta"]
    hinge: Float[np.ndarray, "n_mapping_alpha n_mapping_eta"]

    relative_amplitude: float
    """The fitted amplitude divided by the fitted mean."""

    flat_target: bool
    """Whether the extrema fit at the returned shape favors zero amplitude."""

    stationarity: float
    """The max norm of the gradient of `0.5 |r|^2` in the shape at the solution: the
    error of Danskin's gradient is of its order."""

    presolve_iterations: int
    residual_evaluations: int
    refinement_evaluations: int
    """Residual evaluations in the continuation, included in the total."""

    minimum_mapping_jacobian: float
    """Smallest normalized Jacobian on the finer validation grid."""

    status: int
    """`scipy.optimize.least_squares`'s status: 1 is `gtol` reached, 0 the evaluation
    cap."""

    @property
    def converged(self) -> bool:
        """Whether the trust-region solver met a termination tolerance."""
        return self.status > 0

    @property
    def orientation_preserved(self) -> bool:
        """Whether the Jacobian is positive throughout the validation grid."""
        return self.minimum_mapping_jacobian > 0.0


def solve_landreman_qi_field(
    initial_field: LandremanQIField,
    spectrum: BoozerSurfaceSpectrum,
    settings: LandremanQISettings,
    solve_extrema: bool = False,
) -> LandremanQISolution:
    """The Landreman field closest to the spectrum's field strength at the spectrum's
    iota, from the initial field: its shape at the initial field's extrema, or, with
    `solve_extrema`, its shape and extrema jointly.

    Args:
        initial_field: The starting shape, which also fixes the number of `D` and `s`
            modes and the plane of the maximum, and the starting extrema.
        spectrum: The field strength fitted.
        settings: The residual and the solve.
        solve_extrema: Solve the extrema too, over the physical domain
            `0 < b_min <= b_max` only; otherwise hold the initial field's.

    Returns:
        The solved field, its distance, and how stationary the solve left it.

    Raises:
        ValueError: If JAX runs in 32 bits, which cannot reach the solve's tolerance.
    """
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("The Landreman QI solve needs jax_enable_x64.")
    middle = 0.5 * (initial_field.b_min + initial_field.b_max)
    inverse_middle = 1.0 / middle
    relative_amplitude = 0.5 * (initial_field.b_max - initial_field.b_min) / middle
    # The compiled functions are module-level and take the spectrum as data, so that
    # an outer optimization's many solves of one resolution compile once.
    bound = {
        "data": (
            _with_maximum_plane(
                jnp.asarray(spectrum.bmnc_b),
                spectrum.xn_b,
                initial_field.n_field_periods,
                initial_field.maximum_at_half_period,
            ),
            jnp.asarray(spectrum.iota),
            jnp.asarray(inverse_middle),
            jnp.asarray(relative_amplitude),
            jnp.asarray(spectrum.xm_b),
            jnp.asarray(spectrum.xn_b),
        ),
        "n_field_periods": initial_field.n_field_periods,
        "n_toroidal_harmonics": _n_toroidal_harmonics(
            spectrum.xn_b, initial_field.n_field_periods
        ),
        "n_d_modes": initial_field.D_modes.size,
        "s_modes_shape": initial_field.s_modes.shape,
        "settings": settings,
    }
    residuals = functools.partial(_compiled_residuals, **bound)
    shape = np.concatenate([initial_field.D_modes, initial_field.s_modes.ravel()])
    presolve_iterations = 0
    if settings.presolve_max_iterations > 0:
        presolve = scipy.optimize.minimize(
            functools.partial(
                _numpy_value_and_grad,
                value_and_grad=functools.partial(_compiled_merit, **bound),
            ),
            shape,
            jac=True,
            method="BFGS",
            options={
                "maxiter": settings.presolve_max_iterations,
                "gtol": settings.presolve_gtol,
            },
        )
        shape = presolve.x
        presolve_iterations = int(presolve.nit)
    if not solve_extrema:
        variables = shape
        residuals_of_variables = residuals
        jacobian = functools.partial(_compiled_jacobian, **bound)
        bounds = (-np.inf, np.inf)
    else:
        variables = np.concatenate([shape, [inverse_middle, relative_amplitude]])
        residuals_of_variables = functools.partial(
            _compiled_free_extrema_residuals, **bound
        )
        jacobian = functools.partial(_compiled_free_extrema_jacobian, **bound)
        # The bounds do not depend on the spectrum, so Danskin's gradient stays exact
        # when one is active. v >= 0 keeps the maximum at eta = 0: reversed extrema
        # would put it on the contour eta = pi, which s leaves curved, a field that
        # is not QI.
        bounds = (
            np.concatenate([np.full(shape.size, -np.inf), [0.0, 0.0]]),
            np.concatenate(
                [np.full(shape.size, np.inf), [np.inf, np.nextafter(1.0, 0.0)]]
            ),
        )
    evaluate_jacobian = functools.partial(_numpy_call, function=jacobian)
    least_squares = functools.partial(
        scipy.optimize.least_squares,
        functools.partial(_numpy_call, function=residuals_of_variables),
        # SciPy accepts a callable, but Pyright infers `str` from the default.
        jac=evaluate_jacobian,  # pyright: ignore[reportArgumentType]
        bounds=bounds,
        method="trf",
        ftol=settings.ftol,
        xtol=settings.xtol,
        gtol=settings.gtol,
    )
    result = least_squares(variables, max_nfev=settings.max_residual_evaluations)
    residual_evaluations = int(result.nfev)
    refinement_evaluations = 0
    if result.status == 0 and settings.max_refinement_evaluations > 0:
        result = least_squares(result.x, max_nfev=settings.max_refinement_evaluations)
        refinement_evaluations = int(result.nfev)
        residual_evaluations += refinement_evaluations
    field = _with_shape(initial_field, jnp.asarray(result.x[: shape.size]))
    preferred_amplitude = relative_amplitude
    if solve_extrema:
        inverse_middle, relative_amplitude = result.x[-2:]
        field = field.model_copy(
            update={
                "b_min": float((1.0 - relative_amplitude) / inverse_middle),
                "b_max": float((1.0 + relative_amplitude) / inverse_middle),
            }
        )
        # A projected-gradient test can stop at a positive v when the exact minimum
        # is at zero with a zero multiplier. Solve the affine fit at this shape to
        # distinguish a flat target from a shallow but non-flat well.
        correction = np.linalg.lstsq(result.jac[:, -2:], result.fun, rcond=None)[0]
        preferred_amplitude = relative_amplitude - correction[1]
    n_mapping_alpha, n_mapping_eta = _mapping_grid_sizes(
        settings, field.D_modes.size, field.s_modes.shape
    )
    n_mismatch = settings.n_alpha * settings.n_eta
    minimum_mapping_jacobian = _mapping_jacobian(
        jnp.asarray(field.D_modes),
        jnp.asarray(field.s_modes),
        spectrum.iota / field.n_field_periods,
        n_alpha=2 * n_mapping_alpha - 1,
        n_eta=2 * n_mapping_eta - 1,
    ).min()
    return LandremanQISolution(
        field=field,
        distance=float(result.cost),
        mismatch=result.fun[:n_mismatch].reshape(settings.n_alpha, settings.n_eta),
        hinge=result.fun[n_mismatch:].reshape(n_mapping_alpha, n_mapping_eta),
        relative_amplitude=float(relative_amplitude),
        flat_target=bool(preferred_amplitude <= 1e-8),
        # In the shape only: an extremum on its bound leaves its gradient non-zero.
        stationarity=float(np.max(np.abs(result.grad[: shape.size]))),
        presolve_iterations=presolve_iterations,
        residual_evaluations=residual_evaluations,
        refinement_evaluations=refinement_evaluations,
        minimum_mapping_jacobian=float(minimum_mapping_jacobian),
        status=int(result.status),
    )


def landreman_qi_residuals(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    b_min: Float[jax.Array, ""] | float,
    b_max: Float[jax.Array, ""] | float,
    *,
    solved_field: LandremanQIField,
    xm_b: Int[np.ndarray, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"],
    settings: LandremanQISettings,
) -> LandremanQIResiduals:
    """The residuals at the solved field's shape, held fixed, differentiable in the
    spectrum, its iota and the extrema.

    Args:
        bmnc_b: The spectrum's coefficients.
        iota: The surface's rotational transform.
        b_min: The field's minimum strength.
        b_max: The field's maximum strength.
        solved_field: The field whose shape is held; its extrema are ignored.
        xm_b: The spectrum's poloidal mode numbers.
        xn_b: The spectrum's toroidal mode numbers, including the field periods.
        settings: The residual's grid and hinge.

    Returns:
        The mismatch on the fit grid and the hinge on the denser mapping grid.
    """
    shape = jax.lax.stop_gradient(
        jnp.concatenate(
            [
                jnp.asarray(solved_field.D_modes),
                jnp.asarray(solved_field.s_modes).ravel(),
            ]
        )
    )
    middle = 0.5 * (b_min + b_max)
    return _residuals(
        shape,
        bmnc_b=_with_maximum_plane(
            bmnc_b,
            xn_b,
            solved_field.n_field_periods,
            solved_field.maximum_at_half_period,
        ),
        iota=iota,
        inverse_middle=1.0 / middle,
        relative_amplitude=0.5 * (b_max - b_min) / middle,
        xm_b=jnp.asarray(xm_b),
        xn_b=jnp.asarray(xn_b),
        n_field_periods=solved_field.n_field_periods,
        n_toroidal_harmonics=_n_toroidal_harmonics(xn_b, solved_field.n_field_periods),
        n_d_modes=solved_field.D_modes.size,
        s_modes_shape=solved_field.s_modes.shape,
        settings=settings,
    )


def landreman_qi_distance(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    b_min: Float[jax.Array, ""] | float,
    b_max: Float[jax.Array, ""] | float,
    *,
    solved_field: LandremanQIField,
    xm_b: Int[np.ndarray, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"],
    settings: LandremanQISettings,
) -> Float[jax.Array, ""]:
    """The QI distance `0.5 |r|^2` at the solved field's shape held fixed: its value is
    the envelope's, and its gradient in the spectrum, iota and extrema the envelope's
    (Danskin), exact to the solve's stationarity. Arguments as in
    `landreman_qi_residuals`."""
    residuals = landreman_qi_residuals(
        bmnc_b,
        iota,
        b_min,
        b_max,
        solved_field=solved_field,
        xm_b=xm_b,
        xn_b=xn_b,
        settings=settings,
    )
    return 0.5 * (jnp.sum(residuals.mismatch**2) + jnp.sum(residuals.hinge**2))


class LandremanQIEvaluationSettings(pydantic.BaseModel, frozen=True):
    """The Landreman distance as a metric of a single surface: minimized over the shape,
    the extrema and the plane of the maximum, from several shape seeds, so that it does
    not depend on a caller's warm start or on where the angles' origin lies."""

    solve: LandremanQISettings = LandremanQISettings()

    seed_d_modes: tuple[tuple[float, ...], ...] = (
        (5e-3, -3e-3),
        (-5e-3, 3e-3),
        (2e-2, 0.0),
    )
    """Starts for local shape fits. Zero `D` modes are a saddle of the symmetric
    fit, so every seed is off it."""

    seed_s_modes_shape: tuple[int, int] = (1, 2)

    n_extrema_points: int = 64
    """The square grid of Boozer angles per field period whose `|B|` extrema start the
    joint solve; they do not bound it."""


class LandremanQISeedRun(pydantic.BaseModel):
    """The joint solve of shape and extrema from one shape seed on one plane of the
    maximum."""

    maximum_at_half_period: bool
    distance: float
    stationarity: float
    """The max norm of the gradient in the shape at the solution."""

    presolve_iterations: int
    residual_evaluations: int
    refinement_evaluations: int
    minimum_mapping_jacobian: float
    status: int
    """`scipy.optimize.least_squares`'s status: 0 is the evaluation cap."""

    relative_amplitude: float
    """The fitted amplitude divided by the fitted mean."""

    flat_target: bool
    """The extrema fit at this seed's final shape favors zero amplitude."""


class LandremanQIEvaluation(pydantic.BaseModel):
    solution: LandremanQISolution
    """The lowest-cost fit with positive sampled Jacobian, or the lowest-cost
    attempted fit when all have a nonpositive Jacobian."""

    seed_runs: list[LandremanQISeedRun]
    """One per seed and plane, the settings' seeds with the maximum on `phi_B = 0`
    first, then on `pi / n_fp`: the spread within a plane shows how much the minimum
    depends on the seed."""


def evaluate_landreman_qi_distance(
    spectrum: BoozerSurfaceSpectrum,
    n_field_periods: int,
    settings: LandremanQIEvaluationSettings,
) -> LandremanQIEvaluation:
    """The Landreman QI distance of a surface, minimized over the QI field's shape,
    extrema and plane of the maximum.

    The minimum over the two planes is continuous but not smooth where they tie; an
    optimization that differentiates the distance fixes the plane instead, with
    `solve_landreman_qi_field` from a field that carries it.

    Args:
        spectrum: The surface's field strength.
        n_field_periods: The configuration's number of field periods.
        settings: The seeds and the solves.

    Returns:
        The best solution passing the sampled Jacobian check and each seed's
        convergence record. If all fits fail that check, the lowest attempted
        distance is returned with its failed validation.

    Raises:
        ValueError: If JAX runs in 32 bits.
    """
    field_strength = boozer_field_strength(
        spectrum, n_field_periods, settings.n_extrema_points
    )
    grid_min, grid_max = float(field_strength.min()), float(field_strength.max())
    solutions = [
        solve_landreman_qi_field(
            LandremanQIField(
                n_field_periods=n_field_periods,
                D_modes=np.asarray(d_modes),
                s_modes=np.zeros(settings.seed_s_modes_shape),
                b_min=grid_min,
                b_max=grid_max,
                maximum_at_half_period=maximum_at_half_period,
            ),
            spectrum,
            settings.solve,
            solve_extrema=True,
        )
        for maximum_at_half_period in (False, True)
        for d_modes in settings.seed_d_modes
    ]
    return LandremanQIEvaluation(
        solution=min(
            solutions,
            key=lambda solution: (
                not solution.orientation_preserved,
                solution.distance,
            ),
        ),
        seed_runs=[
            LandremanQISeedRun(
                maximum_at_half_period=solution.field.maximum_at_half_period,
                distance=solution.distance,
                stationarity=solution.stationarity,
                presolve_iterations=solution.presolve_iterations,
                residual_evaluations=solution.residual_evaluations,
                refinement_evaluations=solution.refinement_evaluations,
                minimum_mapping_jacobian=solution.minimum_mapping_jacobian,
                status=solution.status,
                relative_amplitude=solution.relative_amplitude,
                flat_target=solution.flat_target,
            )
            for solution in solutions
        ],
    )


def boozer_field_strength(
    spectrum: BoozerSurfaceSpectrum, n_field_periods: int, n_points: int
) -> Float[np.ndarray, "n_theta n_phi"]:
    """`|B|` on an `n_points` square grid of Boozer angles over one field period."""
    theta = np.linspace(0.0, 2 * np.pi, n_points, endpoint=False)
    phi = np.linspace(0.0, 2 * np.pi / n_field_periods, n_points, endpoint=False)
    angle = (
        spectrum.xm_b[:, None, None] * theta[None, :, None]
        - spectrum.xn_b[:, None, None] * phi[None, None, :]
    )
    return np.einsum("k,kij->ij", spectrum.bmnc_b, np.cos(angle))


def _residuals(
    shape: Float[jax.Array, " n_shape"],
    *,
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    inverse_middle: Float[jax.Array, ""] | float,
    relative_amplitude: Float[jax.Array, ""] | float,
    xm_b: Int[jax.Array, " n_modes"],
    xn_b: Int[jax.Array, " n_modes"],
    n_field_periods: int,
    n_toroidal_harmonics: int,
    n_d_modes: int,
    s_modes_shape: tuple[int, int],
    settings: LandremanQISettings,
) -> LandremanQIResiduals:
    d_modes = shape[:n_d_modes]
    s_modes = shape[n_d_modes:].reshape(s_modes_shape)
    field_lines = jnp.linspace(0.0, 2.0 * jnp.pi, settings.n_alpha)
    alpha, eta = jnp.meshgrid(
        field_lines, jnp.linspace(0.0, jnp.pi, settings.n_eta), indexing="ij"
    )
    iota_tilde = iota / n_field_periods
    phi_tilde = _phi_tilde(
        eta, alpha=alpha, iota_tilde=iota_tilde, d_modes=d_modes, s_modes=s_modes
    )
    phi = phi_tilde / n_field_periods
    # Points the shape pushes below phi = 0 need no fold back into the half period:
    # a stellarator-symmetric cosine series takes the same value at (-theta, -phi).
    # theta_B = alpha is fixed along each field line, so the spectrum there is a 1-D
    # series in phi with one term per toroidal harmonic, cos(m alpha - n phi) =
    # cos(m alpha) cos(n phi) + sin(m alpha) sin(n phi): its coefficients do not depend
    # on the shape, and the shape's Jacobian sums `2 N + 1` harmonics instead of every
    # (m, n) mode of the spectrum.
    harmonic_index = xn_b // n_field_periods + n_toroidal_harmonics
    line_phases = xm_b * field_lines[:, None]
    n_harmonics = 2 * n_toroidal_harmonics + 1
    cosine_coefficients = (
        jnp.zeros((settings.n_alpha, n_harmonics))
        .at[:, harmonic_index]
        .add(jnp.cos(line_phases) * bmnc_b)
    )
    sine_coefficients = (
        jnp.zeros((settings.n_alpha, n_harmonics))
        .at[:, harmonic_index]
        .add(jnp.sin(line_phases) * bmnc_b)
    )
    harmonic_phases = (
        n_field_periods
        * jnp.arange(-n_toroidal_harmonics, n_toroidal_harmonics + 1)
        * phi[..., None]
    )
    actual = jnp.sum(
        cosine_coefficients[:, None, :] * jnp.cos(harmonic_phases)
        + sine_coefficients[:, None, :] * jnp.sin(harmonic_phases),
        axis=-1,
    )
    weights = jnp.outer(
        _trapezoid_weights(settings.n_alpha), _trapezoid_weights(settings.n_eta)
    )
    mismatch = (inverse_middle * actual - 1.0 - relative_amplitude * jnp.cos(eta)) * (
        jnp.sqrt(weights / jnp.sum(weights))
    )
    n_mapping_alpha, n_mapping_eta = _mapping_grid_sizes(
        settings, n_d_modes, s_modes_shape
    )
    mapping_weights = jnp.outer(
        _trapezoid_weights(n_mapping_alpha), _trapezoid_weights(n_mapping_eta)
    )
    jacobian = _mapping_jacobian(
        d_modes, s_modes, iota_tilde, n_alpha=n_mapping_alpha, n_eta=n_mapping_eta
    )
    width = settings.hinge_width
    hinge = (
        jnp.sqrt(
            settings.mapping_jacobian_weight
            * mapping_weights
            / jnp.sum(mapping_weights)
        )
        * width
        * jax.nn.softplus((settings.mapping_jacobian_margin - jacobian) / width)
    )
    return LandremanQIResiduals(mismatch=mismatch, hinge=hinge)


def _mapping_grid_sizes(
    settings: LandremanQISettings, n_d_modes: int, s_modes_shape: tuple[int, int]
) -> tuple[int, int]:
    """Oversample the fit grid and the harmonics that can fold the map between nodes."""
    n_s_eta_modes, n_s_y_modes = s_modes_shape
    return (
        max(2 * settings.n_alpha - 1, 4 * n_s_y_modes + 1),
        max(2 * settings.n_eta - 1, 4 * n_d_modes + 1, 4 * n_s_eta_modes + 1),
    )


@functools.partial(jax.jit, static_argnames=("n_alpha", "n_eta"))
def _mapping_jacobian(
    d_modes: Float[jax.Array, " n_d_modes"],
    s_modes: Float[jax.Array, "n_s_eta_modes n_s_y_modes"],
    iota_tilde: Float[jax.Array, ""] | float,
    *,
    n_alpha: int,
    n_eta: int,
) -> Float[jax.Array, "n_alpha n_eta"]:
    """Evaluate the normalized derivative `d(n_fp phi_B)/d eta` pointwise."""
    alpha, eta = jnp.meshgrid(
        jnp.linspace(0.0, 2.0 * jnp.pi, n_alpha),
        jnp.linspace(0.0, jnp.pi, n_eta),
        indexing="ij",
    )
    _, jacobian = jax.jvp(
        functools.partial(
            _phi_tilde,
            alpha=alpha,
            iota_tilde=iota_tilde,
            d_modes=d_modes,
            s_modes=s_modes,
        ),
        (eta,),
        (jnp.ones_like(eta),),
    )
    return jacobian


def _phi_tilde(
    eta: Float[jax.Array, "n_alpha n_eta"],
    *,
    alpha: Float[jax.Array, "n_alpha n_eta"],
    iota_tilde: Float[jax.Array, ""] | float,
    d_modes: Float[jax.Array, " n_d_modes"],
    s_modes: Float[jax.Array, "n_s_eta_modes n_s_y_modes"],
) -> Float[jax.Array, "n_alpha n_eta"]:
    d_harmonics = jnp.arange(1, d_modes.shape[0] + 1)
    d = jnp.pi - eta + jnp.sin(eta[..., None] * d_harmonics) @ d_modes
    y = alpha + iota_tilde * d
    s = jnp.einsum(
        "...l,...n,ln->...",
        jnp.sin(eta[..., None] * (jnp.arange(s_modes.shape[0]) + 0.5)),
        jnp.sin(y[..., None] * (jnp.arange(s_modes.shape[1]) + 1.0)),
        s_modes,
    )
    return jnp.pi - d - s


_SpectrumAndExtrema = tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]
"""`(bmnc_b, iota, inverse_middle, relative_amplitude, xm_b, xn_b)`."""

_STATIC = (
    "n_field_periods",
    "n_toroidal_harmonics",
    "n_d_modes",
    "s_modes_shape",
    "settings",
)


def _stacked_residuals(
    shape: Float[jax.Array, " n_shape"],
    data: _SpectrumAndExtrema,
    **static,
) -> jax.Array:
    bmnc_b, iota, inverse_middle, relative_amplitude, xm_b, xn_b = data
    residuals = _residuals(
        shape,
        bmnc_b=bmnc_b,
        iota=iota,
        inverse_middle=inverse_middle,
        relative_amplitude=relative_amplitude,
        xm_b=xm_b,
        xn_b=xn_b,
        **static,
    )
    return jnp.concatenate([residuals.mismatch.ravel(), residuals.hinge.ravel()])


def _half_squared_norm(
    shape: Float[jax.Array, " n_shape"], data: _SpectrumAndExtrema, **static
) -> jax.Array:
    return 0.5 * jnp.sum(_stacked_residuals(shape, data, **static) ** 2)


_compiled_residuals = jax.jit(_stacked_residuals, static_argnames=_STATIC)
_compiled_jacobian = jax.jit(jax.jacfwd(_stacked_residuals), static_argnames=_STATIC)
_compiled_merit = jax.jit(
    jax.value_and_grad(_half_squared_norm), static_argnames=_STATIC
)


def _stacked_free_extrema_residuals(
    variables: Float[jax.Array, " n_shape_and_2"],
    data: _SpectrumAndExtrema,
    **static,
) -> jax.Array:
    """The stacked residuals of the shape and `(u, v) = (1, (b_max - b_min) / 2) /
    ((b_min + b_max) / 2)`, the last two variables, whose extrema replace the data's.
    The mismatch, `u |B| - 1 - v cos(eta)` weighted, is linear in them."""
    bmnc_b, iota, _, _, xm_b, xn_b = data
    inverse_middle, relative_amplitude = variables[-2], variables[-1]
    return _stacked_residuals(
        variables[:-2],
        (bmnc_b, iota, inverse_middle, relative_amplitude, xm_b, xn_b),
        **static,
    )


_compiled_free_extrema_residuals = jax.jit(
    _stacked_free_extrema_residuals, static_argnames=_STATIC
)
_compiled_free_extrema_jacobian = jax.jit(
    jax.jacfwd(_stacked_free_extrema_residuals), static_argnames=_STATIC
)


def _numpy_value_and_grad(
    shape: Float[np.ndarray, " n_shape"], *, value_and_grad
) -> tuple[float, np.ndarray]:
    value, grad = value_and_grad(jnp.asarray(shape))
    return float(value), np.asarray(grad)


def _numpy_call(shape: Float[np.ndarray, " n_shape"], *, function) -> np.ndarray:
    return np.asarray(function(jnp.asarray(shape)))


def _with_shape(field: LandremanQIField, shape: jax.Array) -> LandremanQIField:
    n_d_modes = field.D_modes.size
    return field.model_copy(
        update={
            "D_modes": np.asarray(shape[:n_d_modes]),
            "s_modes": np.asarray(shape[n_d_modes:]).reshape(field.s_modes.shape),
        }
    )


def _with_maximum_plane(
    bmnc_b: Float[jax.Array, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"],
    n_field_periods: int,
    maximum_at_half_period: bool,
) -> Float[jax.Array, " n_modes"]:
    """The spectrum shifted by half a field period when the field's maximum is on
    `phi_B = pi / n_fp`, where the construction, which puts it on `phi_B = 0`, can fit
    it. The shift flips the sign of the odd harmonics `n / n_fp`, so both planes
    share the compiled solve."""
    if not maximum_at_half_period:
        return bmnc_b
    return bmnc_b * (-1.0) ** (np.asarray(xn_b) // n_field_periods)


def _trapezoid_weights(n_points: int) -> jax.Array:
    """The weights `w` with `w @ f` the trapezoidal rule of `f` on `[0, 1]`."""
    return jnp.full(n_points, 1.0 / (n_points - 1)).at[jnp.array([0, -1])].multiply(0.5)


def _n_toroidal_harmonics(
    xn_b: Int[np.ndarray, " n_modes"] | Int[jax.Array, " n_modes"],
    n_field_periods: int,
) -> int:
    """The largest `|n| / n_fp` of the spectrum's modes, whose toroidal mode numbers are
    multiples of `n_fp`."""
    return int(np.max(np.abs(np.asarray(xn_b)))) // n_field_periods
