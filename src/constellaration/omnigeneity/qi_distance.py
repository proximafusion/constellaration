r"""Fit a flux surface's field strength to a single-well quasi-isodynamic target.

The mapping and field strength are given by equations (72) and (73) in Landreman and
Catto, "Omnigenity as generalized quasisymmetry," Phys. Plasmas 19, 056103 (2012),
https://doi.org/10.1063/1.3693187. The fit varies the coefficients of both functions
and may also vary the extrema
:math:`B_{min}, B_{max}` and its shape. The Dudt family fixes a linear bounce width
and varies the midpoint and a monotone well spline. The QI distance of a surface's
Boozer spectrum is

.. math::
    d(B_{mn}, \iota, B_{min}, B_{max})
    = \min_{\text{shape}} \tfrac12 \lVert r(\text{shape}; B_{mn}, \iota, B_{min},
    B_{max}) \rVert^2,

The field mismatch is integrated with the map Jacobian so that the loss measures
distance in Boozer angles. A denser grid penalizes or constrains low mapping
Jacobians. A finer grid checks the selected map.

At a unique stationary minimizer on a fixed symmetry plane, Danskin's theorem gives the
gradient as the partial gradient of the Lagrangian at the solved shape. A switch
between minima can be nonsmooth. For example:

    solution = qi_distance.solve_qi_field(initial_field, spectrum, settings)
    # In a JAX pipeline from the boundary to the Boozer spectrum:
    distance = qi_distance.qi_distance(
        bmnc_b, iota, b_min, b_max,
        solved_field=solution.field, xm_b=spectrum.xm_b, xn_b=spectrum.xn_b,
        settings=settings, constraint_multipliers=solution.constraint_multipliers,
    )

The solve runs in SciPy outside JAX transformations and reports its stationarity.

All computations need 64-bit JAX (`jax.config.update("jax_enable_x64", True)`).
"""

import functools
from typing import Callable, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pydantic
import scipy.optimize
from jaxtyping import Float, Int
from vmecpp import _pydantic_numpy as pydantic_numpy

from constellaration.omnigeneity import _qi_maps

_MAXIMUM_RELATIVE_AMPLITUDE = np.nextafter(1.0, 0.0)
_LOG_TWO = float(np.log(2.0))
_SHAPE_SEEDS = ((5e-3, -3e-3), (-5e-3, 3e-3), (2e-2, 0.0))
_MAXIMUM_AT_HALF_PERIOD = {
    "period_start": (False,),
    "half_period": (True,),
    "both": (False, True),
}


class _SingleWellField(pydantic_numpy.BaseModelWithNumpy):
    n_field_periods: int
    b_min: float
    b_max: float
    maximum_at_half_period: bool = False
    bounded_slope_margin: float | None = None
    """The Jacobian floor encoded by the slope coefficients of a bounded map."""

    @property
    def bounded(self) -> bool:
        return self.bounded_slope_margin is not None


class LandremanQIField(_SingleWellField):
    r"""A stellarator-symmetric QI field of the Landreman construction on one surface.

    With :math:`\tilde\iota = \iota / n_{fp}`, Boozer poloidal angle
    :math:`\alpha` and field-strength label :math:`\eta \in [0, \pi]`:

    .. math::
        D(\eta) = \pi - \eta + \sum_{k \ge 1} D_k \sin(k\eta), \quad
        s(\eta, y) = \sum_{l, n} s_{ln} \sin((l + \tfrac12)\eta) \sin((n + 1) y),

        \theta_B = \alpha, \quad
        n_{fp} \varphi_B = \pi (1 + \sigma) - D(\eta) - s(\eta, \alpha + \tilde\iota
        D(\eta)), \quad
        |B| = B_{min} (1 + \epsilon + \epsilon \cos\eta),
        \ \epsilon = \frac{B_{max} - B_{min}}{2 B_{min}},

    :math:`\sigma = 0` places the maximum on :math:`\varphi_B = 0`, and
    :math:`\sigma = 1` places it on :math:`\varphi_B = \pi / n_{fp}`.
    """

    D_modes: Float[np.ndarray, " n_d_modes"]
    s_modes: Float[np.ndarray, "n_s_eta_modes n_s_y_modes"]


class DudtQIField(_SingleWellField):
    """V1 Dudt Fourier map and monotone cubic well in a centered Boozer frame.

    The field-line label is the poloidal angle on the plane halfway between the
    two maximum contours, so reflection exchanges the branches at opposite labels.
    """

    midpoint_modes: Float[np.ndarray, "n_eta_modes n_alpha_modes"]
    """Coefficients of `cos(m eta) sin(n alpha)`, with `m, n` starting at one.
    The constant-in-eta term is set by the maximum-plane boundary condition."""
    well_fractions: Float[np.ndarray, " n_well_modes"]
    """Fractions of the total well depth between consecutive uniform spline knots."""

    @pydantic.field_validator("well_fractions")
    @classmethod
    def _validate_well_fractions(cls, fractions: np.ndarray) -> np.ndarray:
        if np.any(fractions < 0.0) or not np.isclose(
            fractions.sum(), 1.0, atol=1e-12, rtol=0.0
        ):
            raise ValueError("Dudt well fractions must be nonnegative and sum to one.")
        return fractions


QIField = LandremanQIField | DudtQIField


class BoozerSurfaceSpectrum(pydantic_numpy.BaseModelWithNumpy):
    r"""A stellarator-symmetric field strength on one surface in Boozer angles,
    :math:`|B| = \sum_k B_k \cos(m_k \theta_B - n_k \varphi_B)`, with `booz_xform`'s
    convention that :math:`n_k` includes the number of field periods."""

    xm_b: Int[np.ndarray, " n_modes"]
    xn_b: Int[np.ndarray, " n_modes"]
    bmnc_b: Float[np.ndarray, " n_modes"]
    iota: float


class QIDistanceSettings(pydantic.BaseModel, frozen=True):
    """The residual's grid and hinge, and the two stages of the solve; frozen, so that
    the compiled solve can key its cache on it."""

    n_alpha: int = 8
    """Minimum poloidal nodes for the mismatch. The target map may need more."""

    resolve_boozer_poloidal_modes: bool = False
    """Raise the poloidal grid size to resolve the equilibrium's Boozer spectrum."""

    n_eta: int = 9
    """Contour levels per well branch, including the minimum and maximum."""

    solver: Literal["trf", "trust-ncg", "slsqp"] = "slsqp"
    """SciPy solver. `trust-ncg` uses a generalized Gauss–Newton Hessian and
    profiles out the extrema when they are fitted."""

    jacobian_penalty: Literal[
        "squared_softplus", "softplus", "constraint", "by_construction"
    ] = "constraint"
    """Treatment of the map Jacobian margin. `constraint` requires `solver='slsqp'`
    and enforces the margin at the sampled nodes. `by_construction` builds the margin
    into the map slopes."""

    mapping_jacobian_margin: float = 0.05
    """The orientation margin for `d (n_fp phi_B) / d eta`; the straight map has
    unit Jacobian."""

    mapping_jacobian_weight: float = 50.0
    """Strength of the soft orientation penalty relative to the field mismatch."""

    hinge_width: float = 0.02
    """The width `w` of the hinge `w softplus((margin - J) / w)`: the Gauss-Newton
    model and Danskin's gradient need a smooth residual."""

    presolve_max_iterations: int = 1000
    """BFGS iterations on `0.5 |r|^2` before the trust region; 0 skips the presolve,
    as a re-solve from the last solved field wants."""

    presolve_gtol: float = 1e-2
    """The presolve only has to land in the trust region's basin."""

    max_residual_evaluations: int = 200
    """Initial budget of residual evaluations for TRF or iterations for `minimize`."""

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


class QIDistanceResiduals(NamedTuple):
    mismatch: Float[jax.Array, "n_alpha n_eta"]
    """The field-strength difference, weighted by the square root of each node's
    trapezoidal weight times the map Jacobian, and normalized by the fitted midpoint
    of the field extrema."""

    hinge: Float[jax.Array, "n_mapping_alpha n_mapping_eta"]
    """Residual representation of the Jacobian penalty. Empty for hard constraints."""


class QIDistanceSolution(pydantic_numpy.BaseModelWithNumpy):
    field: QIField
    """The solved shape and its fixed or fitted extrema."""

    distance: float
    """`0.5 |r|^2` at the solved shape."""

    mismatch: Float[np.ndarray, "n_alpha n_eta"]
    hinge: Float[np.ndarray, "n_mapping_alpha n_mapping_eta"] | None = None
    """The Jacobian penalty residuals; `None` where the Jacobian is constrained or
    bounded instead."""

    constraint_multipliers: Float[np.ndarray, " n_constraints"] | None = None
    """Multipliers of the sampled Jacobian lower bounds in grid order."""

    relative_amplitude: float
    """The fitted amplitude divided by the fitted mean."""

    flat_target: bool
    """Whether the extrema fit at the returned shape favors zero amplitude."""

    stationarity: float
    """The infinity norm of the Lagrangian gradient in the shape at the solution."""

    presolve_iterations: int
    residual_evaluations: int
    refinement_evaluations: int
    """Residual evaluations in the continuation, included in the total."""

    minimum_mapping_jacobian: float
    """Smallest normalized Jacobian on the finer validation grid."""

    status: int
    """Positive for success, zero for the solve budget, and negative for failure."""

    @property
    def converged(self) -> bool:
        """Whether the solver met a termination tolerance."""
        return self.status > 0

    @property
    def orientation_preserved(self) -> bool:
        """Whether the Jacobian is positive throughout the validation grid."""
        return self.minimum_mapping_jacobian > 0.0


def solve_qi_field(
    initial_field: QIField,
    spectrum: BoozerSurfaceSpectrum,
    settings: QIDistanceSettings,
    solve_extrema: bool = False,
) -> QIDistanceSolution:
    """Fit a QI target to the spectrum's field strength at the spectrum's
    iota, using the initial shape and optionally optimizing the extrema as well.

    Args:
        initial_field: The starting shape, which also fixes the number of `D` and `s`
            modes and the plane of the maximum, and the starting extrema.
        spectrum: The field strength fitted.
        settings: The residual and the solve.
        solve_extrema: Solve the extrema too, over the physical domain
            `0 < b_min <= b_max` only; otherwise hold the initial field's profile.

    Returns:
        The solved field, its distance, and how stationary the solve left it.

    Raises:
        ValueError: If JAX runs in 32 bits, which cannot reach the solve's tolerance.
    """
    hard_constraint = settings.jacobian_penalty == "constraint"
    bounded = settings.jacobian_penalty == "by_construction"
    if hard_constraint and settings.solver != "slsqp":
        raise ValueError("A hard Jacobian constraint requires the SLSQP solver.")
    if bounded and not 0.0 < settings.mapping_jacobian_margin < 1.0:
        raise ValueError(
            "A bounded map requires a Jacobian margin between zero and one."
        )
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("The QI distance solve needs jax_enable_x64.")
    if isinstance(initial_field, DudtQIField):
        return _solve_dudt_field(initial_field, spectrum, settings, solve_extrema)
    middle = 0.5 * (initial_field.b_min + initial_field.b_max)
    inverse_middle = 1.0 / middle
    relative_amplitude = 0.5 * (initial_field.b_max - initial_field.b_min) / middle
    n_alpha = _fit_n_alpha(settings, initial_field.s_modes.shape[1], spectrum.xm_b)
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
        "n_alpha": n_alpha,
        "settings": settings,
    }
    residuals = functools.partial(_compiled_residuals, **bound)
    shape = np.concatenate([initial_field.D_modes, initial_field.s_modes.ravel()])
    presolve_iterations = 0
    if settings.presolve_max_iterations > 0 and not hard_constraint:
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
    profile_extrema = solve_extrema and settings.solver == "trust-ncg"
    if profile_extrema:
        variables = shape
        residuals_of_variables = functools.partial(
            _compiled_residuals, profile_extrema=True, **bound
        )
        jacobian = functools.partial(_compiled_jacobian, profile_extrema=True, **bound)
        bounds = (-np.inf, np.inf)
    elif not solve_extrema:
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
                [np.full(shape.size, np.inf), [np.inf, _MAXIMUM_RELATIVE_AMPLITUDE]]
            ),
        )
    evaluate_residuals = functools.partial(_numpy_call, function=residuals_of_variables)
    evaluate_jacobian = functools.partial(_numpy_call, function=jacobian)
    n_mapping_alpha, n_mapping_eta = _mapping_grid_sizes(
        settings, initial_field.D_modes.size, initial_field.s_modes.shape
    )
    n_mismatch = n_alpha * settings.n_eta
    if settings.solver == "trf":
        least_squares = functools.partial(
            scipy.optimize.least_squares,
            evaluate_residuals,
            # SciPy accepts a callable, but Pyright infers `str` from the default.
            jac=evaluate_jacobian,  # pyright: ignore[reportArgumentType]
            bounds=bounds,
            method="trf",
            ftol=settings.ftol,
            xtol=settings.xtol,
            gtol=settings.gtol,
        )
    else:
        constraint = None
        if hard_constraint:
            constraint_options = dict(
                iota_tilde=spectrum.iota / initial_field.n_field_periods,
                n_d_modes=initial_field.D_modes.size,
                s_modes_shape=initial_field.s_modes.shape,
                n_alpha=n_mapping_alpha,
                n_eta=n_mapping_eta,
            )
            constraint = scipy.optimize.NonlinearConstraint(
                functools.partial(
                    _numpy_call,
                    function=functools.partial(
                        _compiled_constraint, **constraint_options
                    ),
                ),
                settings.mapping_jacobian_margin,
                np.inf,
                jac=functools.partial(  # pyright: ignore[reportArgumentType]
                    _numpy_call,
                    function=functools.partial(
                        _compiled_constraint_jacobian, **constraint_options
                    ),
                ),
            )
        least_squares = functools.partial(
            _minimize_residuals,
            evaluate_residuals,
            jac=evaluate_jacobian,
            bounds=bounds,
            constraint=constraint,
            settings=settings,
            n_mismatch=n_mismatch,
            hinge_scale=(
                np.zeros(0)
                if bounded
                else np.asarray(
                    _hinge_scale(settings, n_mapping_alpha, n_mapping_eta)
                ).ravel()
            ),
        )
    result, residual_evaluations, refinement_evaluations = _run_residual_solver(
        least_squares, variables, settings
    )
    field = _with_shape(initial_field, jnp.asarray(result.x[: shape.size])).model_copy(
        update={
            "bounded_slope_margin": settings.mapping_jacobian_margin
            if bounded
            else None
        }
    )
    preferred_amplitude = relative_amplitude
    if solve_extrema:
        if profile_extrema:
            inverse_middle, relative_amplitude = np.asarray(
                _compiled_profiled_extrema(jnp.asarray(result.x), **bound)
            )
            preferred_amplitude = relative_amplitude
        else:
            inverse_middle, relative_amplitude = result.x[-2:]
            # A projected-gradient test can stop at a positive v when the exact
            # minimum is at zero with a zero multiplier. Solve the affine fit at
            # this shape to distinguish a flat target from a shallow well.
            correction = np.linalg.lstsq(result.jac[:, -2:], result.fun, rcond=None)[0]
            preferred_amplitude = relative_amplitude - correction[1]
        field = field.model_copy(
            update={
                "b_min": float((1.0 - relative_amplitude) / inverse_middle),
                "b_max": float((1.0 + relative_amplitude) / inverse_middle),
            }
        )
    if bounded:
        minimum_mapping_jacobian = settings.mapping_jacobian_margin
    else:
        minimum_mapping_jacobian = float(
            _mapping_jacobian(
                jnp.asarray(field.D_modes),
                jnp.asarray(field.s_modes),
                spectrum.iota / field.n_field_periods,
                n_alpha=2 * n_mapping_alpha - 1,
                n_eta=2 * n_mapping_eta - 1,
            ).min()
        )
    return QIDistanceSolution(
        field=field,
        distance=float(result.cost),
        mismatch=result.fun[:n_mismatch].reshape(n_alpha, settings.n_eta),
        hinge=None
        if hard_constraint or bounded
        else result.fun[n_mismatch:].reshape(n_mapping_alpha, n_mapping_eta),
        constraint_multipliers=result.get("constraint_multipliers"),
        relative_amplitude=float(relative_amplitude),
        flat_target=bool(preferred_amplitude <= 1e-8),
        # In the shape only: an extremum on its bound leaves its gradient non-zero.
        stationarity=float(np.max(np.abs(result.grad[: shape.size]))),
        presolve_iterations=presolve_iterations,
        residual_evaluations=residual_evaluations,
        refinement_evaluations=refinement_evaluations,
        minimum_mapping_jacobian=minimum_mapping_jacobian,
        status=int(result.status),
    )


def qi_distance_residuals(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    b_min: Float[jax.Array, ""] | float,
    b_max: Float[jax.Array, ""] | float,
    *,
    solved_field: QIField,
    xm_b: Int[np.ndarray, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"],
    settings: QIDistanceSettings,
) -> QIDistanceResiduals:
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
        The Boozer-weighted mismatch and the optional penalty on the denser grid.
    """
    bounded_margin = (
        settings.mapping_jacobian_margin
        if settings.jacobian_penalty == "by_construction"
        else None
    )
    if solved_field.bounded_slope_margin != bounded_margin:
        raise ValueError(
            "The settings must match the solved field's map representation."
        )
    middle = 0.5 * (b_min + b_max)
    relative_amplitude = 0.5 * (b_max - b_min) / middle
    nfp = solved_field.n_field_periods
    phased_spectrum = _with_maximum_plane(
        bmnc_b, xn_b, nfp, solved_field.maximum_at_half_period
    )
    if isinstance(solved_field, DudtQIField):
        return _dudt_residuals(
            jax.lax.stop_gradient(jnp.asarray(solved_field.midpoint_modes)),
            relative_amplitude
            * jax.lax.stop_gradient(jnp.asarray(solved_field.well_fractions)),
            1.0 / middle,
            phased_spectrum,
            jnp.asarray(xm_b),
            jnp.asarray(xn_b) / nfp,
            iota / nfp,
            settings,
            n_alpha=_fit_n_alpha(settings, solved_field.midpoint_modes.shape[1], xm_b),
        )
    shape = jax.lax.stop_gradient(
        jnp.concatenate(
            [
                jnp.asarray(solved_field.D_modes),
                jnp.asarray(solved_field.s_modes).ravel(),
            ]
        )
    )
    return _residuals(
        shape,
        bmnc_b=phased_spectrum,
        iota=iota,
        inverse_middle=1.0 / middle,
        relative_amplitude=relative_amplitude,
        xm_b=jnp.asarray(xm_b),
        xn_b=jnp.asarray(xn_b),
        n_field_periods=solved_field.n_field_periods,
        n_toroidal_harmonics=_n_toroidal_harmonics(xn_b, solved_field.n_field_periods),
        n_d_modes=solved_field.D_modes.size,
        s_modes_shape=solved_field.s_modes.shape,
        n_alpha=_fit_n_alpha(settings, solved_field.s_modes.shape[1], xm_b),
        settings=settings,
    ).residuals


def qi_distance(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    b_min: Float[jax.Array, ""] | float,
    b_max: Float[jax.Array, ""] | float,
    *,
    solved_field: QIField,
    xm_b: Int[np.ndarray, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"],
    settings: QIDistanceSettings,
    constraint_multipliers: Float[np.ndarray, " n_constraints"] | None = None,
) -> Float[jax.Array, ""]:
    """The optimized score with its envelope derivative at the solved shape.

    Pass the solution's `constraint_multipliers` for a hard Landreman Jacobian
    constraint. Dudt's constraint is independent of rotational transform.
    Other arguments follow `qi_distance_residuals`.
    """
    residuals = qi_distance_residuals(
        bmnc_b,
        iota,
        b_min,
        b_max,
        solved_field=solved_field,
        xm_b=xm_b,
        xn_b=xn_b,
        settings=settings,
    )
    distance = 0.5 * (jnp.sum(residuals.mismatch**2) + jnp.sum(residuals.hinge**2))
    if settings.jacobian_penalty == "constraint" and isinstance(
        solved_field, LandremanQIField
    ):
        if constraint_multipliers is None:
            raise ValueError("Pass the solved Jacobian constraint multipliers.")
        n_alpha, n_eta = _mapping_grid_sizes(
            settings, solved_field.D_modes.size, solved_field.s_modes.shape
        )
        jacobian = _mapping_jacobian(
            jax.lax.stop_gradient(jnp.asarray(solved_field.D_modes)),
            jax.lax.stop_gradient(jnp.asarray(solved_field.s_modes)),
            iota / solved_field.n_field_periods,
            n_alpha=n_alpha,
            n_eta=n_eta,
        ).ravel()
        multipliers = jax.lax.stop_gradient(jnp.asarray(constraint_multipliers))
        # Preserve the primal score and supply the constraint term in its derivative.
        distance -= multipliers @ (jacobian - jax.lax.stop_gradient(jacobian))
    return distance


class QIDistanceEvaluationSettings(pydantic.BaseModel, frozen=True):
    """The QI distance on a single surface, minimized over the shape, the extrema and
    the selected planes of the maximum, from several shape seeds, so that it does not
    depend on a caller's warm start or, with both planes, on where the angles' origin
    lies."""

    solve: QIDistanceSettings = QIDistanceSettings()

    parameterization: Literal["landreman", "dudt"] = "dudt"
    """The Landreman cosine or Dudt monotone-spline target family."""

    seed_d_modes: tuple[tuple[float, ...], ...] = _SHAPE_SEEDS
    """Starts for local shape fits. Zero `D` modes are a saddle of the symmetric
    fit, so every seed is off it."""

    seed_s_modes_shape: tuple[int, int] = (1, 2)
    """Shape of the Landreman `s` modes or Dudt midpoint modes."""

    dudt_midpoint_seeds: tuple[tuple[float, ...], ...] = _SHAPE_SEEDS
    """Initial Dudt midpoint coefficients in row-major order, padded with zeros."""

    dudt_well_modes: int = pydantic.Field(default=3, ge=1)
    """Number of increments between well knots. V1 generation stored 50 increments."""

    n_extrema_points: int = 64
    """The square grid of Boozer angles per field period whose `|B|` extrema start the
    joint solve; they do not bound it."""

    maximum_plane: Literal["period_start", "half_period", "both"] = "both"
    """Where the target's `|B|` maximum lies: at the start of the field period, half a
    period later, or the better of the two. A single plane fits half as many seeds
    and keeps the distance smooth where the planes would tie, but scores a field
    whose maximum lies on the other plane against the wrong family."""


class QIDistanceSeedRun(pydantic.BaseModel):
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
    """Positive for success, zero for the solve budget, and negative for failure."""

    relative_amplitude: float
    """The fitted amplitude divided by the fitted mean."""

    flat_target: bool
    """The extrema fit at this seed's final shape favors zero amplitude."""


class QIDistanceEvaluation(pydantic.BaseModel):
    solution: QIDistanceSolution
    """The lowest-cost converged, orientation-preserving fit.

    If none meets both checks, this holds the lowest-cost orientation-preserving
    fit for diagnostics, or the lowest-cost attempted fit if all fail orientation.
    """

    seed_runs: list[QIDistanceSeedRun]
    """One per seed and plane, the settings' seeds with the maximum on `phi_B = 0`
    first, then on `pi / n_fp`: the spread within a plane shows how much the minimum
    depends on the seed."""


def evaluate_qi_distance(
    spectrum: BoozerSurfaceSpectrum,
    n_field_periods: int,
    settings: QIDistanceEvaluationSettings,
) -> QIDistanceEvaluation:
    """The QI distance of a surface, minimized over the target field's shape,
    extrema and the planes of the maximum that `settings.maximum_plane` selects.

    The minimum over both planes is continuous but not smooth where they tie; an
    optimization that differentiates the distance fixes the plane instead, with
    `maximum_plane` or with `solve_qi_field` from a field that carries it.

    Args:
        spectrum: The surface's field strength.
        n_field_periods: The configuration's number of field periods.
        settings: The seeds and the solves.

    Returns:
        The best converged, orientation-preserving fit and each seed's convergence
        record. If none meets both checks, the returned solution is diagnostic.

    Raises:
        ValueError: If JAX runs in 32 bits.
    """
    field_strength = boozer_field_strength(
        spectrum, n_field_periods, settings.n_extrema_points
    )
    grid_min, grid_max = float(field_strength.min()), float(field_strength.max())
    seeds: list[QIField]
    if settings.parameterization == "dudt":
        n_eta_modes, n_alpha_modes = settings.seed_s_modes_shape
        n_modes = n_eta_modes * n_alpha_modes
        # A sampled cosine profile gives a common starting well for the two families.
        knots = np.linspace(0.0, np.pi, settings.dudt_well_modes + 1)
        fractions = -0.5 * np.diff(np.cos(knots))
        seeds = [
            DudtQIField(
                n_field_periods=n_field_periods,
                midpoint_modes=np.pad(seed, (0, n_modes - len(seed))).reshape(
                    settings.seed_s_modes_shape
                ),
                well_fractions=fractions,
                b_min=grid_min,
                b_max=grid_max,
                maximum_at_half_period=plane,
            )
            for plane in _MAXIMUM_AT_HALF_PERIOD[settings.maximum_plane]
            for seed in settings.dudt_midpoint_seeds
        ]
    else:
        seeds = [
            LandremanQIField(
                n_field_periods=n_field_periods,
                D_modes=np.asarray(d_modes),
                s_modes=np.zeros(settings.seed_s_modes_shape),
                b_min=grid_min,
                b_max=grid_max,
                maximum_at_half_period=plane,
            )
            for plane in _MAXIMUM_AT_HALF_PERIOD[settings.maximum_plane]
            for d_modes in settings.seed_d_modes
        ]
    solutions = [
        solve_qi_field(seed, spectrum, settings.solve, solve_extrema=True)
        for seed in seeds
    ]
    return QIDistanceEvaluation(
        solution=min(
            solutions,
            key=lambda solution: (
                not (solution.converged and solution.orientation_preserved),
                not solution.orientation_preserved,
                solution.distance,
            ),
        ),
        seed_runs=[
            QIDistanceSeedRun(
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


class _ResidualEvaluation(NamedTuple):
    residuals: QIDistanceResiduals
    inverse_middle: jax.Array
    relative_amplitude: jax.Array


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
    n_alpha: int,
    settings: QIDistanceSettings,
    profile_extrema: bool = False,
) -> _ResidualEvaluation:
    d_modes = shape[:n_d_modes]
    s_modes = shape[n_d_modes:].reshape(s_modes_shape)
    bounded = settings.jacobian_penalty == "by_construction"
    field_lines = jnp.linspace(0.0, 2.0 * jnp.pi, n_alpha)
    eta = jnp.linspace(0.0, jnp.pi, settings.n_eta)
    iota_tilde = iota / n_field_periods
    if bounded:
        branch = _qi_maps.bounded_landreman_branch(
            eta / jnp.pi,
            field_lines,
            d_modes,
            s_modes,
            settings.mapping_jacobian_margin,
        )
        actual = _qi_maps.field_along_boozer_lines(
            branch.x, field_lines, xm_b, xn_b / n_field_periods, bmnc_b, iota_tilde
        )
    else:
        branch = _fourier_landreman_branch(
            eta, field_lines, d_modes, s_modes, iota_tilde
        )
        actual = _field_at_fixed_poloidal_angles(
            branch.x,
            field_lines,
            bmnc_b,
            xm_b,
            xn_b,
            n_field_periods,
            n_toroidal_harmonics,
        )
    root_weight = _boozer_residual_weights(branch.jacobian, bounded=bounded)
    cosine = jnp.cos(eta)
    if profile_extrema:
        extrema = _profiled_extrema(
            actual * root_weight, cosine * root_weight, root_weight
        )
        inverse_middle, relative_amplitude = extrema[0], extrema[1]
    mismatch = root_weight * (
        inverse_middle * actual - 1.0 - relative_amplitude * cosine
    )
    if settings.jacobian_penalty in ("constraint", "by_construction"):
        hinge = jnp.empty((0, 0), dtype=mismatch.dtype)
    else:
        hinge = _jacobian_hinge(d_modes, s_modes, iota_tilde, settings)
    return _ResidualEvaluation(
        QIDistanceResiduals(mismatch=mismatch, hinge=hinge),
        jnp.asarray(inverse_middle),
        jnp.asarray(relative_amplitude),
    )


def _fit_n_alpha(
    settings: QIDistanceSettings, n_map_modes: int, xm_b: Int[np.ndarray, " n_modes"]
) -> int:
    # A periodic endpoint is repeated and the Nyquist sine vanishes on the grid.
    n_alpha = max(settings.n_alpha, 2 * n_map_modes + 2)
    if settings.resolve_boozer_poloidal_modes:
        n_alpha = max(n_alpha, 2 * int(np.max(np.abs(xm_b))) + 2)
    return n_alpha


def _fourier_landreman_branch(
    eta: jax.Array,
    poloidal_angles: jax.Array,
    d_modes: jax.Array,
    s_modes: jax.Array,
    iota_tilde: jax.Array | float,
) -> _qi_maps.Branch:
    alpha, eta_grid = jnp.meshgrid(poloidal_angles, eta, indexing="ij")
    x, jacobian = jax.jvp(
        functools.partial(
            _phi_tilde,
            alpha=alpha,
            iota_tilde=iota_tilde,
            d_modes=d_modes,
            s_modes=s_modes,
        ),
        (eta_grid,),
        (jnp.ones_like(eta_grid),),
    )
    return _qi_maps.Branch(x=x, jacobian=jacobian)


def _field_at_fixed_poloidal_angles(
    phi_tilde: jax.Array,
    field_lines: jax.Array,
    bmnc_b: jax.Array,
    xm_b: jax.Array,
    xn_b: jax.Array,
    n_field_periods: int,
    n_toroidal_harmonics: int,
) -> jax.Array:
    phi = phi_tilde / n_field_periods
    # Points the shape pushes below phi = 0 need no fold back into the half period:
    # a stellarator-symmetric cosine series takes the same value at (-theta, -phi).
    # Each row has a fixed theta_B, so the spectrum there is a 1-D
    # series in phi with one term per toroidal harmonic, cos(m alpha - n phi) =
    # cos(m alpha) cos(n phi) + sin(m alpha) sin(n phi): its coefficients do not depend
    # on the shape, and the shape's Jacobian sums `2 N + 1` harmonics instead of every
    # (m, n) mode of the spectrum.
    harmonic_index = xn_b // n_field_periods + n_toroidal_harmonics
    line_phases = xm_b * field_lines[:, None]
    n_harmonics = 2 * n_toroidal_harmonics + 1
    cosine_coefficients = (
        jnp.zeros((field_lines.size, n_harmonics))
        .at[:, harmonic_index]
        .add(jnp.cos(line_phases) * bmnc_b)
    )
    sine_coefficients = (
        jnp.zeros((field_lines.size, n_harmonics))
        .at[:, harmonic_index]
        .add(jnp.sin(line_phases) * bmnc_b)
    )
    harmonic_phases = (
        n_field_periods
        * jnp.arange(-n_toroidal_harmonics, n_toroidal_harmonics + 1)
        * phi[..., None]
    )
    return jnp.sum(
        cosine_coefficients[:, None, :] * jnp.cos(harmonic_phases)
        + sine_coefficients[:, None, :] * jnp.sin(harmonic_phases),
        axis=-1,
    )


def _boozer_residual_weights(jacobian: jax.Array, *, bounded: bool) -> jax.Array:
    n_alpha, n_eta = jacobian.shape
    weights = jnp.outer(_trapezoid_weights(n_alpha), _trapezoid_weights(n_eta))
    if bounded:
        return jnp.sqrt(weights / jnp.sum(weights) * jacobian)
    # Continue sqrt(J) smoothly near zero for trial points that approach a fold.
    width = 1e-3
    away_from_fold = jacobian >= width
    safe_jacobian = jax.lax.select(
        away_from_fold, jacobian, jnp.full_like(jacobian, width)
    )
    root_jacobian = jax.lax.select(
        away_from_fold,
        jnp.sqrt(safe_jacobian),
        jnp.sqrt(width) * jnp.exp(0.5 * (jnp.minimum(jacobian / width, 1.0) - 1.0)),
    )
    return jnp.sqrt(weights / jnp.sum(weights)) * root_jacobian


def _profiled_extrema(
    field: Float[jax.Array, "n_alpha n_eta"],
    cosine: Float[jax.Array, "n_alpha n_eta"],
    constant: Float[jax.Array, "n_alpha n_eta"],
) -> Float[jax.Array, " 2"]:
    """Solve the weighted affine fit in the two extrema variables in closed form."""
    field_norm = jnp.maximum(jnp.sum(field**2), jnp.finfo(field.dtype).tiny)
    offset = jnp.sum(field * constant) / field_norm
    slope = jnp.sum(field * cosine) / field_norm
    perpendicular_constant = constant - field * offset
    perpendicular_cosine = cosine - field * slope
    perpendicular_norm = jnp.maximum(
        jnp.sum(perpendicular_cosine**2), jnp.finfo(field.dtype).tiny
    )
    amplitude = jnp.clip(
        -jnp.sum(perpendicular_constant * perpendicular_cosine) / perpendicular_norm,
        0.0,
        _MAXIMUM_RELATIVE_AMPLITUDE,
    )
    inverse_middle = offset + slope * amplitude
    # If the fit of u at the relaxed minimizer is negative, convexity puts its
    # physical minimizer on u = 0. This can only arise for a nonphysical input |B|.
    boundary_amplitude = jnp.clip(
        -jnp.sum(constant * cosine) / jnp.sum(cosine**2),
        0.0,
        _MAXIMUM_RELATIVE_AMPLITUDE,
    )
    return jnp.stack(
        [
            jnp.maximum(inverse_middle, 0.0),
            jnp.where(inverse_middle >= 0.0, amplitude, boundary_amplitude),
        ]
    )


def _jacobian_hinge(
    d_modes: Float[jax.Array, " n_d_modes"],
    s_modes: Float[jax.Array, "n_s_eta_modes n_s_y_modes"],
    iota_tilde: Float[jax.Array, ""] | float,
    settings: QIDistanceSettings,
) -> Float[jax.Array, "n_mapping_alpha n_mapping_eta"]:
    n_s_eta_modes, n_s_y_modes = s_modes.shape
    n_mapping_alpha, n_mapping_eta = _mapping_grid_sizes(
        settings, d_modes.size, (n_s_eta_modes, n_s_y_modes)
    )
    jacobian = _mapping_jacobian(
        d_modes, s_modes, iota_tilde, n_alpha=n_mapping_alpha, n_eta=n_mapping_eta
    )
    return _orientation_residual(jacobian, settings)


def _orientation_residual(
    jacobian: jax.Array, settings: QIDistanceSettings
) -> jax.Array:
    n_mapping_alpha, n_mapping_eta = jacobian.shape
    hinge = jax.nn.softplus(
        (settings.mapping_jacobian_margin - jacobian) / settings.hinge_width
    )
    if settings.jacobian_penalty == "softplus":
        # Match the slopes of both penalties at the margin. The tiny offset
        # keeps the square-root derivative finite when softplus underflows.
        hinge = jnp.sqrt(2.0 * _LOG_TWO * hinge + jnp.finfo(hinge.dtype).tiny)
    return _hinge_scale(settings, n_mapping_alpha, n_mapping_eta) * hinge


def _dudt_residuals(
    midpoint: jax.Array,
    increments: jax.Array,
    inverse_middle: jax.Array | float,
    bmnc: jax.Array,
    xm: jax.Array,
    toroidal_modes: jax.Array,
    iota_tilde: jax.Array | float,
    settings: QIDistanceSettings,
    *,
    n_alpha: int,
) -> QIDistanceResiduals:
    alpha = jnp.linspace(0.0, 2.0 * jnp.pi, n_alpha)
    # Centering the field-line label makes the two branches equivalent by reflection.
    level = jnp.linspace(-1.0, 0.0, settings.n_eta)
    bounded = settings.jacobian_penalty == "by_construction"
    limit = 1.0 - settings.mapping_jacobian_margin if bounded else None
    branch = _qi_maps.dudt_map(level, alpha, midpoint, limit)
    actual = _qi_maps.field_along_boozer_lines(
        branch.x, alpha, xm, toroidal_modes, bmnc, iota_tilde
    )
    depth = _qi_maps.dudt_well_profile(jnp.abs(level), increments)
    mismatch = _boozer_residual_weights(branch.jacobian, bounded=bounded) * (
        inverse_middle * actual - (1.0 - jnp.sum(increments)) - depth
    )
    if settings.jacobian_penalty in ("constraint", "by_construction"):
        return QIDistanceResiduals(mismatch, jnp.empty((0, 0), dtype=mismatch.dtype))
    n_alpha, n_eta = _dudt_mapping_grid(settings, midpoint.shape)
    mapping = _qi_maps.dudt_map(
        jnp.linspace(0.0, 1.0, n_eta),
        jnp.linspace(0.0, 2.0 * jnp.pi, n_alpha),
        midpoint,
        None,
    )
    return QIDistanceResiduals(
        mismatch, _orientation_residual(mapping.jacobian, settings)
    )


def _dudt_mapping_grid(
    settings: QIDistanceSettings, shape: tuple[int, ...]
) -> tuple[int, int]:
    n_eta_modes, n_alpha_modes = shape
    return max(2 * settings.n_alpha - 1, 4 * n_alpha_modes + 1), max(
        2 * settings.n_eta - 1, 4 * n_eta_modes + 1
    )


class _DudtSpectrumAndWell(NamedTuple):
    bmnc: jax.Array
    xm: jax.Array
    toroidal_modes: jax.Array
    iota_tilde: jax.Array
    increments: jax.Array
    inverse_middle: jax.Array


def _dudt_stacked_residuals(
    variables: jax.Array,
    data: _DudtSpectrumAndWell,
    *,
    midpoint_shape: tuple[int, int],
    n_alpha: int,
    settings: QIDistanceSettings,
    solve_extrema: bool,
) -> jax.Array:
    n_eta_modes, n_alpha_modes = midpoint_shape
    n_midpoint = n_eta_modes * n_alpha_modes
    midpoint = variables[:n_midpoint].reshape(midpoint_shape)
    increments = variables[n_midpoint:-1] if solve_extrema else data.increments
    inverse_middle = variables[-1] if solve_extrema else data.inverse_middle
    residuals = _dudt_residuals(
        midpoint,
        increments,
        inverse_middle,
        data.bmnc,
        data.xm,
        data.toroidal_modes,
        data.iota_tilde,
        settings,
        n_alpha=n_alpha,
    )
    return jnp.concatenate((residuals.mismatch.ravel(), residuals.hinge.ravel()))


_DUDT_STATIC = ("midpoint_shape", "n_alpha", "settings", "solve_extrema")
_compiled_dudt_residuals = jax.jit(
    _dudt_stacked_residuals, static_argnames=_DUDT_STATIC
)
_compiled_dudt_jacobian = jax.jit(
    jax.jacfwd(_dudt_stacked_residuals), static_argnames=_DUDT_STATIC
)


def _solve_dudt_field(
    initial: DudtQIField,
    spectrum: BoozerSurfaceSpectrum,
    settings: QIDistanceSettings,
    solve_extrema: bool,
) -> QIDistanceSolution:
    if settings.solver != "slsqp":
        raise ValueError("The Dudt fit uses SLSQP for its spline profile constraints.")
    midpoint_shape = initial.midpoint_modes.shape
    n_midpoint = int(initial.midpoint_modes.size)
    middle = 0.5 * (initial.b_min + initial.b_max)
    amplitude = 0.5 * (initial.b_max - initial.b_min) / middle
    increments = amplitude * initial.well_fractions
    nfp = initial.n_field_periods
    data = _DudtSpectrumAndWell(
        _with_maximum_plane(
            jnp.asarray(spectrum.bmnc_b),
            spectrum.xn_b,
            nfp,
            initial.maximum_at_half_period,
        ),
        jnp.asarray(spectrum.xm_b),
        jnp.asarray(spectrum.xn_b / nfp),
        jnp.asarray(spectrum.iota / nfp),
        jnp.asarray(increments),
        jnp.asarray(1.0 / middle),
    )
    n_alpha = _fit_n_alpha(settings, midpoint_shape[1], spectrum.xm_b)
    static = dict(
        data=data,
        midpoint_shape=midpoint_shape,
        n_alpha=n_alpha,
        settings=settings,
        solve_extrema=solve_extrema,
    )
    variables = initial.midpoint_modes.ravel()
    if solve_extrema:
        variables = np.concatenate((variables, increments, [1.0 / middle]))
    lower = np.concatenate(
        (np.full(n_midpoint, -np.inf), np.zeros(variables.size - n_midpoint))
    )
    bounded = settings.jacobian_penalty == "by_construction"
    constrained = settings.jacobian_penalty == "constraint"
    n_alpha_map, n_eta_map = _dudt_mapping_grid(settings, midpoint_shape)
    # With one eta harmonic, the largest slope perturbation is at the maximum.
    mapping_levels = jnp.linspace(1.0, 0.0, 1 if midpoint_shape[0] == 1 else n_eta_map)
    n_mismatch = n_alpha * settings.n_eta
    linear_rows = []
    lower_margin = []
    if solve_extrema:
        row = np.zeros(variables.size)
        row[n_midpoint:-1] = -1.0
        linear_rows.append(row[None, :])
        lower_margin.append(np.array([-_MAXIMUM_RELATIVE_AMPLITUDE]))
    if constrained:
        # Reflecting alpha reverses the slope perturbation, covering both arms.
        basis = _qi_maps.dudt_midpoint_basis(
            mapping_levels,
            jnp.linspace(0.0, 2.0 * jnp.pi, n_alpha_map, endpoint=False),
            midpoint_shape,
        )
        rows = np.einsum("an,km->akmn", basis.alpha, basis.slope).reshape(
            -1, n_midpoint
        )
        rows = np.pad(rows, ((0, 0), (0, variables.size - n_midpoint)))
        linear_rows.append(rows)
        lower_margin.append(
            np.full(rows.shape[0], settings.mapping_jacobian_margin - 1.0)
        )
    constraint = None
    if linear_rows:
        matrix = np.concatenate(linear_rows)
        constraint = scipy.optimize.LinearConstraint(
            matrix,
            np.concatenate(lower_margin),  # pyright: ignore[reportArgumentType]
            np.inf,
        )
    solve = functools.partial(
        _minimize_residuals,
        functools.partial(
            _numpy_call, function=functools.partial(_compiled_dudt_residuals, **static)
        ),
        jac=functools.partial(
            _numpy_call, function=functools.partial(_compiled_dudt_jacobian, **static)
        ),
        bounds=(lower, np.full(variables.size, np.inf)),
        constraint=constraint,
        settings=settings,
        n_mismatch=n_mismatch,
        hinge_scale=np.zeros(0),
        scale_from_jacobian=True,
    )
    result, evaluations, refinements = _run_residual_solver(solve, variables, settings)
    midpoint = result.x[:n_midpoint].reshape(midpoint_shape)
    fractions = initial.well_fractions
    if solve_extrema:
        inverse_middle = result.x[-1]
        increments = result.x[n_midpoint:-1]
        amplitude = min(float(increments.sum()), _MAXIMUM_RELATIVE_AMPLITUDE)
        if amplitude > 0.0:
            fractions = increments / increments.sum()
        middle = 1.0 / inverse_middle
    field = initial.model_copy(
        update={
            "midpoint_modes": midpoint,
            "well_fractions": fractions,
            "bounded_slope_margin": settings.mapping_jacobian_margin
            if bounded
            else None,
            "b_min": float(middle * (1.0 - amplitude))
            if solve_extrema
            else initial.b_min,
            "b_max": float(middle * (1.0 + amplitude))
            if solve_extrema
            else initial.b_max,
        }
    )
    if bounded:
        minimum_jacobian = settings.mapping_jacobian_margin
    else:
        minimum_jacobian = float(
            _qi_maps.dudt_map(
                jnp.linspace(
                    1.0, 0.0, 1 if midpoint_shape[0] == 1 else 2 * n_eta_map - 1
                ),
                jnp.linspace(0.0, 2.0 * jnp.pi, 2 * n_alpha_map + 1),
                jnp.asarray(midpoint),
                None,
            ).jacobian.min()
        )
    return QIDistanceSolution(
        field=field,
        distance=float(result.cost),
        mismatch=result.fun[:n_mismatch].reshape(n_alpha, settings.n_eta),
        hinge=None
        if bounded or constrained
        else result.fun[n_mismatch:].reshape(n_alpha_map, n_eta_map),
        relative_amplitude=float(amplitude),
        flat_target=bool(amplitude <= 1e-8),
        stationarity=float(np.max(np.abs(result.grad[:n_midpoint]))),
        presolve_iterations=0,
        residual_evaluations=evaluations,
        refinement_evaluations=refinements,
        minimum_mapping_jacobian=minimum_jacobian,
        status=int(result.status),
    )


def _hinge_scale(
    settings: QIDistanceSettings, n_alpha: int, n_eta: int
) -> Float[jax.Array, "n_alpha n_eta"]:
    weights = jnp.outer(_trapezoid_weights(n_alpha), _trapezoid_weights(n_eta))
    return settings.hinge_width * jnp.sqrt(
        settings.mapping_jacobian_weight * weights / weights.sum()
    )


def _mapping_grid_sizes(
    settings: QIDistanceSettings, n_d_modes: int, s_modes_shape: tuple[int, int]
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
    "n_alpha",
    "settings",
)


def _evaluate_residuals_at_shape(
    shape: Float[jax.Array, " n_shape"],
    data: _SpectrumAndExtrema,
    **static,
) -> _ResidualEvaluation:
    bmnc_b, iota, inverse_middle, relative_amplitude, xm_b, xn_b = data
    return _residuals(
        shape,
        bmnc_b=bmnc_b,
        iota=iota,
        inverse_middle=inverse_middle,
        relative_amplitude=relative_amplitude,
        xm_b=xm_b,
        xn_b=xn_b,
        **static,
    )


def _stacked_residuals(
    shape: Float[jax.Array, " n_shape"],
    data: _SpectrumAndExtrema,
    **static,
) -> jax.Array:
    residuals = _evaluate_residuals_at_shape(shape, data, **static).residuals
    return jnp.concatenate([residuals.mismatch.ravel(), residuals.hinge.ravel()])


def _half_squared_norm(
    shape: Float[jax.Array, " n_shape"], data: _SpectrumAndExtrema, **static
) -> jax.Array:
    return 0.5 * jnp.sum(_stacked_residuals(shape, data, **static) ** 2)


_compiled_residuals = jax.jit(
    _stacked_residuals, static_argnames=(*_STATIC, "profile_extrema")
)
_compiled_jacobian = jax.jit(
    jax.jacfwd(_stacked_residuals), static_argnames=(*_STATIC, "profile_extrema")
)
_compiled_merit = jax.jit(
    jax.value_and_grad(_half_squared_norm), static_argnames=_STATIC
)


@functools.partial(jax.jit, static_argnames=_STATIC)
def _compiled_profiled_extrema(
    shape: Float[jax.Array, " n_shape"], data: _SpectrumAndExtrema, **static
) -> Float[jax.Array, " 2"]:
    result = _evaluate_residuals_at_shape(shape, data, profile_extrema=True, **static)
    return jnp.stack([result.inverse_middle, result.relative_amplitude])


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


def _constraint_jacobians(
    variables: Float[jax.Array, " n_variables"],
    iota_tilde: float,
    *,
    n_d_modes: int,
    s_modes_shape: tuple[int, int],
    n_alpha: int,
    n_eta: int,
) -> Float[jax.Array, " n_constraints"]:
    n_s_eta, n_s_y = s_modes_shape
    return _mapping_jacobian(
        variables[:n_d_modes],
        variables[n_d_modes : n_d_modes + n_s_eta * n_s_y].reshape(s_modes_shape),
        iota_tilde,
        n_alpha=n_alpha,
        n_eta=n_eta,
    ).ravel()


_CONSTRAINT_STATIC = ("n_d_modes", "s_modes_shape", "n_alpha", "n_eta")
_compiled_constraint = jax.jit(
    _constraint_jacobians, static_argnames=_CONSTRAINT_STATIC
)
_compiled_constraint_jacobian = jax.jit(
    jax.jacfwd(_constraint_jacobians), static_argnames=_CONSTRAINT_STATIC
)


_ArrayFunction = Callable[[np.ndarray], np.ndarray]


class _SolveOutcome(NamedTuple):
    result: scipy.optimize.OptimizeResult
    evaluations: int
    refinement_evaluations: int


def _run_residual_solver(
    solve: Callable[..., scipy.optimize.OptimizeResult],
    initial: np.ndarray,
    settings: QIDistanceSettings,
) -> _SolveOutcome:
    result = solve(initial, max_nfev=settings.max_residual_evaluations)
    evaluations = int(result.nfev)
    refinements = 0
    if result.status == 0 and settings.max_refinement_evaluations > 0:
        result = solve(result.x, max_nfev=settings.max_refinement_evaluations)
        refinements = int(result.nfev)
    return _SolveOutcome(result, evaluations + refinements, refinements)


class _LeastSquaresObjective:
    """Share the residual and its Jacobian across the scalar optimizer callbacks."""

    def __init__(
        self,
        fun: _ArrayFunction,
        jac: _ArrayFunction,
        n_mismatch: int,
        hinge_scale: np.ndarray,
        single_softplus: bool,
    ) -> None:
        self._fun = fun
        self._jac = jac
        self._n_mismatch = n_mismatch
        self._hinge_scale = hinge_scale
        self._single_softplus = single_softplus
        self._point: np.ndarray | None = None
        self._residual: np.ndarray
        self._jacobian: np.ndarray | None = None

    def residual(self, point: np.ndarray) -> np.ndarray:
        if self._point is None or not np.array_equal(point, self._point):
            self._point = point.copy()
            self._residual = self._fun(point)
            self._jacobian = None
        return self._residual

    def jacobian(self, point: np.ndarray) -> np.ndarray:
        self.residual(point)
        if self._jacobian is None:
            self._jacobian = self._jac(point)
        return self._jacobian

    def value(self, point: np.ndarray, *, scale: np.ndarray | float = 1.0) -> float:
        residual = self.residual(point * scale)
        return float(0.5 * (residual @ residual))

    def gradient(
        self, point: np.ndarray, *, scale: np.ndarray | float = 1.0
    ) -> np.ndarray:
        physical_point = point * scale
        return (self.jacobian(physical_point).T @ self.residual(physical_point)) * scale

    def hessian(self, point: np.ndarray) -> np.ndarray:
        jacobian = self.jacobian(point)
        if not np.any(self._hinge_scale):
            return jacobian.T @ jacobian
        softplus = self.residual(point)[self._n_mismatch :] / self._hinge_scale
        if self._single_softplus:
            softplus = softplus**2 / (2.0 * _LOG_TWO)
        # With s = softplus(t), s/expm1(s) equals s*(1-sigmoid(t))/sigmoid(t).
        # It recovers the outer loss curvature from the residual Jacobian rows.
        ratio = np.ones_like(softplus)
        np.divide(
            softplus * np.exp(-softplus),
            -np.expm1(-softplus),
            out=ratio,
            where=softplus > 0.0,
        )
        curvature = 2.0 * ratio if self._single_softplus else 1.0 + ratio
        mismatch_rows = jacobian[: self._n_mismatch]
        hinge_rows = np.sqrt(curvature[:, None]) * jacobian[self._n_mismatch :]
        return mismatch_rows.T @ mismatch_rows + hinge_rows.T @ hinge_rows


def _minimize_residuals(
    fun: _ArrayFunction,
    initial: np.ndarray,
    *,
    jac: _ArrayFunction,
    bounds: tuple[float, float] | tuple[np.ndarray, np.ndarray],
    constraint: scipy.optimize.LinearConstraint
    | scipy.optimize.NonlinearConstraint
    | None,
    settings: QIDistanceSettings,
    n_mismatch: int,
    hinge_scale: np.ndarray,
    scale_from_jacobian: bool = False,
    max_nfev: int,
) -> scipy.optimize.OptimizeResult:
    """Run the scalar optimizer and adapt its diagnostics to the least-squares fit."""
    objective = _LeastSquaresObjective(
        fun, jac, n_mismatch, hinge_scale, settings.jacobian_penalty == "softplus"
    )
    if settings.solver == "trust-ncg":
        result = scipy.optimize.minimize(
            objective.value,
            initial,
            jac=objective.gradient,
            hess=objective.hessian,
            method="trust-ncg",
            options={"gtol": settings.gtol, "maxiter": max_nfev},
        )
        budget_status = 1
    else:
        scale = np.ones_like(initial)
        solver_constraint = constraint
        if scale_from_jacobian:
            if isinstance(constraint, scipy.optimize.NonlinearConstraint):
                raise ValueError(
                    "Jacobian-based SLSQP scaling requires linear constraints."
                )
            # Balance Gauss–Newton curvature while limiting steps in weak directions.
            norms = np.linalg.norm(objective.jacobian(initial), axis=0)
            np.divide(1.0, np.maximum(norms, 1e-3), out=scale, where=norms > 0.0)
            if isinstance(constraint, scipy.optimize.LinearConstraint):
                solver_constraint = scipy.optimize.LinearConstraint(
                    np.asarray(constraint.A) * scale,
                    constraint.lb,  # pyright: ignore[reportArgumentType]
                    constraint.ub,  # pyright: ignore[reportArgumentType]
                )
        result = scipy.optimize.minimize(
            functools.partial(objective.value, scale=scale),
            initial / scale,
            jac=functools.partial(objective.gradient, scale=scale),
            method="SLSQP",
            bounds=scipy.optimize.Bounds(
                bounds[0] / scale,  # pyright: ignore[reportArgumentType]
                bounds[1] / scale,  # pyright: ignore[reportArgumentType]
            ),
            constraints=[] if solver_constraint is None else [solver_constraint],
            options={"ftol": max(settings.ftol, 1e-13), "maxiter": max_nfev},
        )
        result.x = result.x * scale
        budget_status = 9
    multipliers = None
    gradient = objective.gradient(result.x)
    success = result.success
    if constraint is not None:
        if isinstance(constraint, scipy.optimize.LinearConstraint):
            constraint_rows = np.asarray(constraint.A)
            slack = constraint_rows @ result.x - constraint.lb
        else:
            slack = constraint.fun(result.x) - constraint.lb
            constraint_jac = constraint.jac
            assert callable(constraint_jac)
            constraint_rows = constraint_jac(result.x)
        multipliers = result.get("multipliers")
        if multipliers is None:
            multipliers = _fit_constraint_multipliers(
                result.x, gradient, slack, constraint_rows, bounds
            )
        gradient -= constraint_rows.T @ multipliers
        success = success and np.min(slack) >= -1e-8
    return scipy.optimize.OptimizeResult(
        x=result.x,
        fun=objective.residual(result.x),
        jac=objective.jacobian(result.x),
        cost=result.fun,
        grad=gradient,
        nfev=result.nfev,
        status=1 if success else (0 if result.status == budget_status else -1),
        constraint_multipliers=multipliers,
    )


def _fit_constraint_multipliers(
    variables: np.ndarray,
    gradient: np.ndarray,
    slack: np.ndarray,
    constraint_rows: np.ndarray,
    bounds: tuple[float, float] | tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Recover the nonnegative active multipliers on SciPy releases without them."""
    active_tol = 1e-7
    active = slack <= active_tol
    identity = np.eye(variables.size)
    rows = np.concatenate(
        [
            constraint_rows[active],
            identity[variables - bounds[0] <= active_tol],
            -identity[bounds[1] - variables <= active_tol],
        ]
    )
    multipliers = np.zeros_like(slack)
    if np.any(active):
        multipliers[active] = scipy.optimize.nnls(rows.T, gradient)[0][: active.sum()]
    return multipliers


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
