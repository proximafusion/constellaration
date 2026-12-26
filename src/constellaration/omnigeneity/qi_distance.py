r"""Fit a flux surface's field strength to a single-well quasi-isodynamic target.

The target is the omnigenous field of Dudt et al. (2024) in a centered Boozer frame:
a Fourier map places each `|B|` level on each field line between the two maximum
contours, and a monotone cubic spline sets the well. The fit varies the map's
midpoint coefficients and may also vary the well and the field scale. The QI distance
of a surface's Boozer spectrum is

.. math::
    d(B_{mn}, \iota, B_{min}, B_{max})
    = \min_{\text{shape}} \tfrac12 \lVert r(\text{shape}; B_{mn}, \iota, B_{min},
    B_{max}) \rVert^2,

The field mismatch is integrated with the map Jacobian so that the loss measures
distance in Boozer angles. A denser grid penalizes or constrains low mapping
Jacobians. A finer grid checks the selected map.

At a unique stationary minimizer on a fixed symmetry plane, Danskin's theorem gives the
gradient as the partial gradient of the loss at the solved shape; the constraints do
not depend on the spectrum. A switch between minima can be nonsmooth. For example:

    solution = qi_distance.solve_qi_field(initial_field, spectrum, settings)
    # In a JAX pipeline from the boundary to the Boozer spectrum:
    distance = qi_distance.qi_distance(
        bmnc_b, iota, b_min, b_max,
        solved_field=solution.field, xm_b=spectrum.xm_b, xn_b=spectrum.xn_b,
        settings=settings,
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
from constellaration.utils import pytree

_MAXIMUM_RELATIVE_AMPLITUDE = np.nextafter(1.0, 0.0)
_LOG_TWO = float(np.log(2.0))
_MAXIMUM_AT_HALF_PERIOD = {
    "period_start": (False,),
    "half_period": (True,),
    "both": (False, True),
}


class DudtQIField(pydantic_numpy.BaseModelWithNumpy):
    """V1 Dudt Fourier map and monotone cubic well in a centered Boozer frame.

    The field-line label is the poloidal angle on the plane halfway between the
    two maximum contours, so reflection exchanges the branches at opposite labels.
    """

    n_field_periods: int
    b_min: float
    b_max: float
    maximum_at_half_period: bool = False
    bounded_slope_margin: float | None = None
    """The Jacobian floor encoded by the slope coefficients of a bounded map."""

    midpoint_modes: Float[np.ndarray, "n_eta_modes n_alpha_modes"]
    """Coefficients of `cos(m eta) sin(n alpha)`, with `m, n` starting at one.
    The constant-in-eta term is set by the maximum-plane boundary condition."""
    well_fractions: Float[np.ndarray, " n_well_modes"]
    """Fractions of the total well depth between consecutive uniform spline knots."""

    @property
    def bounded(self) -> bool:
        return self.bounded_slope_margin is not None

    @pydantic.field_validator("well_fractions")
    @classmethod
    def _validate_well_fractions(cls, fractions: np.ndarray) -> np.ndarray:
        if np.any(fractions < 0.0) or not np.isclose(
            fractions.sum(), 1.0, atol=1e-12, rtol=0.0
        ):
            raise ValueError("Dudt well fractions must be nonnegative and sum to one.")
        return fractions


# The extrema, midpoint modes and well fractions are leaves, so that a joint
# optimization can differentiate the distance to a target field in them.
pytree.register_pydantic_data(
    DudtQIField,
    meta_fields=["n_field_periods", "maximum_at_half_period", "bounded_slope_margin"],
)


class BoozerSurfaceSpectrum(pydantic_numpy.BaseModelWithNumpy):
    r"""A stellarator-symmetric field strength on one surface in Boozer angles,
    :math:`|B| = \sum_k B_k \cos(m_k \theta_B - n_k \varphi_B)`, with `booz_xform`'s
    convention that :math:`n_k` includes the number of field periods."""

    xm_b: Int[np.ndarray, " n_modes"]
    xn_b: Int[np.ndarray, " n_modes"]
    bmnc_b: Float[np.ndarray, " n_modes"]
    iota: float


class QIDistanceSettings(pydantic.BaseModel, frozen=True):
    """The residual's grid and hinge, and the solve's budgets; frozen, so that the
    compiled solve can key its cache on it."""

    n_alpha: int = 16
    """Minimum poloidal nodes for the mismatch. The target map may need more."""

    resolve_boozer_poloidal_modes: bool = False
    """Raise the poloidal grid size to resolve the equilibrium's Boozer spectrum."""

    n_eta: int = 32
    """Contour levels per well branch, including the minimum and maximum."""

    jacobian_penalty: Literal[
        "squared_softplus", "softplus", "constraint", "by_construction"
    ] = "constraint"
    """Treatment of the map Jacobian margin. `constraint` enforces the margin at the
    sampled nodes. `by_construction` builds the margin into the map slopes."""

    mapping_jacobian_margin: float = 0.05
    """The orientation margin for `d (n_fp phi_B) / d eta`; the straight map has
    unit Jacobian."""

    mapping_jacobian_weight: float = 50.0
    """Strength of the soft orientation penalty relative to the field mismatch."""

    hinge_width: float = 0.02
    """The width `w` of the hinge `w softplus((margin - J) / w)`: Danskin's gradient
    needs a smooth residual."""

    max_residual_evaluations: int = 1000
    """Initial budget of SLSQP iterations."""

    max_refinement_evaluations: int = 800
    """The continuation budget for a capped fit. Zero skips the continuation."""

    ftol: float = 1e-15
    """Relative decrease of `0.5 |r|^2` below which SLSQP stops, raised to `1e-13`
    if lower."""


class QIDistanceResiduals(NamedTuple):
    mismatch: Float[jax.Array, "n_alpha n_eta"]
    """The field-strength difference, weighted by the square root of each node's
    trapezoidal weight times the map Jacobian, and normalized by the fitted midpoint
    of the field extrema."""

    hinge: Float[jax.Array, "n_mapping_alpha n_mapping_eta"]
    """Residual representation of the Jacobian penalty. Empty for hard constraints."""


class QIDistanceSolution(pydantic_numpy.BaseModelWithNumpy):
    field: DudtQIField
    """The solved shape and its fixed or fitted extrema."""

    distance: float
    """`0.5 |r|^2` at the solved shape."""

    mismatch: Float[np.ndarray, "n_alpha n_eta"]
    hinge: Float[np.ndarray, "n_mapping_alpha n_mapping_eta"] | None = None
    """The Jacobian penalty residuals; `None` where the Jacobian is constrained or
    bounded instead."""

    relative_amplitude: float
    """The fitted amplitude divided by the fitted mean."""

    flat_target: bool
    """Whether the fitted well has no depth."""

    stationarity: float
    """The infinity norm of the Lagrangian gradient in the shape at the solution."""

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
    initial_field: DudtQIField,
    spectrum: BoozerSurfaceSpectrum,
    settings: QIDistanceSettings,
    solve_extrema: bool = False,
) -> QIDistanceSolution:
    """Fit a QI target to the spectrum's field strength at the spectrum's
    iota, using the initial shape and optionally optimizing the extrema as well.

    Args:
        initial_field: The starting shape, which also fixes the numbers of midpoint
            and well modes, the plane of the maximum, and the starting extrema.
        spectrum: The field strength fitted.
        settings: The residual and the solve.
        solve_extrema: Solve the well and the field scale too, keeping the well
            monotone and below the field scale; otherwise hold the initial field's
            well and extrema.

    Returns:
        The solved field, its distance, and how stationary the solve left it.

    Raises:
        ValueError: If a bounded map's Jacobian margin is not between zero and one,
            or if JAX runs in 32 bits, which cannot reach the solve's tolerance.
    """
    bounded = settings.jacobian_penalty == "by_construction"
    constrained = settings.jacobian_penalty == "constraint"
    if bounded and not 0.0 < settings.mapping_jacobian_margin < 1.0:
        raise ValueError(
            "A bounded map requires a Jacobian margin between zero and one."
        )
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("The QI distance solve needs jax_enable_x64.")
    midpoint_shape = initial_field.midpoint_modes.shape
    n_midpoint = int(initial_field.midpoint_modes.size)
    middle = 0.5 * (initial_field.b_min + initial_field.b_max)
    amplitude = 0.5 * (initial_field.b_max - initial_field.b_min) / middle
    increments = amplitude * initial_field.well_fractions
    nfp = initial_field.n_field_periods
    data = _DudtSpectrumAndWell(
        _with_maximum_plane(
            jnp.asarray(spectrum.bmnc_b),
            spectrum.xn_b,
            nfp,
            initial_field.maximum_at_half_period,
        ),
        jnp.asarray(spectrum.xm_b),
        jnp.asarray(spectrum.xn_b / nfp),
        jnp.asarray(spectrum.iota / nfp),
        jnp.asarray(increments),
        jnp.asarray(1.0 / middle),
    )
    n_alpha = _fit_n_alpha(settings, midpoint_shape[1], spectrum.xm_b)
    # The compiled functions are module-level and take the spectrum as data, so that
    # an outer optimization's many solves of one resolution compile once.
    static = dict(
        data=data,
        midpoint_shape=midpoint_shape,
        n_alpha=n_alpha,
        settings=settings,
        solve_extrema=solve_extrema,
    )
    variables = initial_field.midpoint_modes.ravel()
    if solve_extrema:
        variables = np.concatenate((variables, increments, [1.0 / middle]))
    lower = np.concatenate(
        (np.full(n_midpoint, -np.inf), np.zeros(variables.size - n_midpoint))
    )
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
    )
    result, evaluations, refinements = _run_residual_solver(solve, variables, settings)
    midpoint = result.x[:n_midpoint].reshape(midpoint_shape)
    fractions = initial_field.well_fractions
    if solve_extrema:
        inverse_middle = result.x[-1]
        increments = result.x[n_midpoint:-1]
        amplitude = min(float(increments.sum()), _MAXIMUM_RELATIVE_AMPLITUDE)
        if amplitude > 0.0:
            fractions = increments / increments.sum()
        middle = 1.0 / inverse_middle
    field = initial_field.model_copy(
        update={
            "midpoint_modes": midpoint,
            "well_fractions": fractions,
            "bounded_slope_margin": settings.mapping_jacobian_margin
            if bounded
            else None,
            "b_min": float(middle * (1.0 - amplitude))
            if solve_extrema
            else initial_field.b_min,
            "b_max": float(middle * (1.0 + amplitude))
            if solve_extrema
            else initial_field.b_max,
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
        residual_evaluations=evaluations,
        refinement_evaluations=refinements,
        minimum_mapping_jacobian=minimum_jacobian,
        status=int(result.status),
    )


def qi_distance_residuals(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    b_min: Float[jax.Array, ""] | float,
    b_max: Float[jax.Array, ""] | float,
    *,
    solved_field: DudtQIField,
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

    Raises:
        ValueError: If the settings and the solved field disagree on whether the map
            is bounded by construction.
    """
    return _field_residuals(
        bmnc_b,
        iota,
        b_min,
        b_max,
        jax.lax.stop_gradient(jnp.asarray(solved_field.midpoint_modes)),
        jax.lax.stop_gradient(jnp.asarray(solved_field.well_fractions)),
        field=solved_field,
        xm_b=xm_b,
        xn_b=xn_b,
        settings=settings,
    )


class QITargetFieldDistance(NamedTuple):
    distance: Float[jax.Array, ""]
    """`0.5 |r|^2` of the spectrum against the target field."""

    mapping_jacobian: Float[jax.Array, "n_mapping_alpha n_mapping_eta"]
    """The target map's Jacobian `d (n_fp phi_B) / d eta` at the nodes where the fit
    constrains it; the target is QI only while it stays positive."""


def target_field_distance(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    *,
    field: DudtQIField,
    xm_b: Int[np.ndarray, " n_modes"] | Int[jax.Array, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"] | Int[jax.Array, " n_modes"],
    settings: QIDistanceSettings,
) -> QITargetFieldDistance:
    """The distance of a surface's field strength to a given QI target field, without
    a fit, differentiable in the spectrum, its iota and every parameter of the field,
    so that an optimization can vary the field jointly with the boundary.

    The target is a QI field only while `0 < b_min <= b_max`, its well fractions are
    nonnegative and sum to one, and its map Jacobian is positive. The fit keeps the
    Jacobian at or above `settings.mapping_jacobian_margin` at the returned nodes;
    a joint optimization has to impose the same.

    Args:
        bmnc_b: The spectrum's coefficients.
        iota: The surface's rotational transform.
        field: The target field, including its extrema.
        xm_b: The spectrum's poloidal mode numbers.
        xn_b: The spectrum's toroidal mode numbers, including the field periods.
        settings: The residual's grid and Jacobian treatment.

    Returns:
        The distance and the target map's Jacobian at the constrained nodes.

    Raises:
        ValueError: If the settings and the field disagree on whether the map is
            bounded by construction.
    """
    midpoint = jnp.asarray(field.midpoint_modes)
    residuals = _field_residuals(
        bmnc_b,
        iota,
        field.b_min,
        field.b_max,
        midpoint,
        jnp.asarray(field.well_fractions),
        field=field,
        xm_b=xm_b,
        xn_b=xn_b,
        settings=settings,
    )
    n_alpha_map, n_eta_map = _dudt_mapping_grid(settings, midpoint.shape)
    bounded = settings.jacobian_penalty == "by_construction"
    mapping = _qi_maps.dudt_map(
        # The nodes of the fit's linear Jacobian constraints.
        jnp.linspace(1.0, 0.0, 1 if midpoint.shape[0] == 1 else n_eta_map),
        jnp.linspace(0.0, 2.0 * jnp.pi, n_alpha_map, endpoint=False),
        midpoint,
        1.0 - settings.mapping_jacobian_margin if bounded else None,
    )
    return QITargetFieldDistance(
        distance=0.5
        * (jnp.sum(residuals.mismatch**2) + jnp.sum(residuals.hinge**2)),
        mapping_jacobian=mapping.jacobian,
    )


def qi_distance(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    b_min: Float[jax.Array, ""] | float,
    b_max: Float[jax.Array, ""] | float,
    *,
    solved_field: DudtQIField,
    xm_b: Int[np.ndarray, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"],
    settings: QIDistanceSettings,
) -> Float[jax.Array, ""]:
    """The optimized score with its envelope derivative at the solved shape.

    The Jacobian constraints and the well bounds do not depend on the spectrum, its
    iota or the extrema, so the envelope derivative needs no multiplier term.
    Arguments follow `qi_distance_residuals`.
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
    return 0.5 * (jnp.sum(residuals.mismatch**2) + jnp.sum(residuals.hinge**2))


class QIDistanceEvaluationSettings(pydantic.BaseModel, frozen=True):
    """The QI distance on a single surface, minimized over the shape, the extrema and
    the selected planes of the maximum, from several shape seeds, so that it does not
    depend on a caller's warm start or, with both planes, on where the angles' origin
    lies."""

    solve: QIDistanceSettings = QIDistanceSettings()

    midpoint_modes_shape: tuple[int, int] = (3, 11)
    """The numbers of `eta` and `alpha` harmonics of the midpoint map, the shape of
    `DudtQIField.midpoint_modes`."""

    midpoint_seeds: tuple[tuple[float, ...], ...] = ((0.0, 2e-2),)
    """Initial midpoint coefficients in row-major order, padded with zeros."""

    well_modes: int = pydantic.Field(default=12, ge=1)
    """Number of increments between well knots. V1 generation stored 50 increments."""

    n_extrema_points: int = 64
    """The square grid of Boozer angles per field period whose `|B|` extrema start the
    joint solve; they do not bound it."""

    maximum_plane: Literal["period_start", "half_period", "both"] = "period_start"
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

    residual_evaluations: int
    refinement_evaluations: int
    minimum_mapping_jacobian: float
    status: int
    """Positive for success, zero for the solve budget, and negative for failure."""

    relative_amplitude: float
    """The fitted amplitude divided by the fitted mean."""

    flat_target: bool
    """The fitted well at this seed's final shape has no depth."""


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
    n_eta_modes, n_alpha_modes = settings.midpoint_modes_shape
    n_modes = n_eta_modes * n_alpha_modes
    # Every seed starts from the well of a sampled cosine profile.
    knots = np.linspace(0.0, np.pi, settings.well_modes + 1)
    fractions = -0.5 * np.diff(np.cos(knots))
    seeds = [
        DudtQIField(
            n_field_periods=n_field_periods,
            midpoint_modes=np.pad(seed, (0, n_modes - len(seed))).reshape(
                settings.midpoint_modes_shape
            ),
            well_fractions=fractions,
            b_min=grid_min,
            b_max=grid_max,
            maximum_at_half_period=plane,
        )
        for plane in _MAXIMUM_AT_HALF_PERIOD[settings.maximum_plane]
        for seed in settings.midpoint_seeds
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


def fitted_qi_distance(
    bmnc_b: jax.Array,
    iota: jax.Array,
    xm_b: jax.Array,
    xn_b: jax.Array,
    n_field_periods: int,
    settings: QIDistanceEvaluationSettings,
) -> jax.Array:
    """Refit the Dudt target in a JAX pipeline and differentiate its optimal loss.

    The SciPy fit runs on the host. Its envelope derivative holds the fitted
    map and well parameters fixed; switches between minima can be nonsmooth.
    An invalid fit raises rather than substituting a distance or gradient.
    """

    def evaluate(bmnc, transform, xm, xn, *, derivative=False):
        spectrum = BoozerSurfaceSpectrum(
            bmnc_b=np.asarray(bmnc),
            iota=float(transform),
            xm_b=np.asarray(xm),
            xn_b=np.asarray(xn),
        )
        solution = evaluate_qi_distance(spectrum, n_field_periods, settings).solution
        if not (solution.converged and solution.orientation_preserved):
            raise ValueError("Dudt QI fit did not converge with a positive Jacobian")
        value = np.asarray(solution.distance, dtype=spectrum.bmnc_b.dtype)
        if not derivative:
            return value
        field = solution.field
        middle = (field.b_min + field.b_max) / 2
        amplitude = (field.b_max - field.b_min) / (2 * middle)
        n_alpha = _fit_n_alpha(settings.solve, field.midpoint_modes.shape[1], xm)
        grad_b, grad_iota = _dudt_spectrum_gradient(
            bmnc,
            transform,
            xm,
            xn,
            field.midpoint_modes,
            amplitude * field.well_fractions,
            1 / middle,
            n_field_periods=n_field_periods,
            n_alpha=n_alpha,
            maximum_at_half_period=field.maximum_at_half_period,
            settings=settings.solve,
        )
        return value, np.asarray(grad_b), np.asarray(grad_iota)

    value_spec = jax.ShapeDtypeStruct((), bmnc_b.dtype)

    @jax.custom_jvp
    def distance(bmnc, transform, xm, xn):
        return jax.pure_callback(
            evaluate, value_spec, bmnc, transform, xm, xn, vmap_method="sequential"
        )

    @distance.defjvp
    def distance_jvp(primals, tangents):
        specs = (
            value_spec,
            jax.ShapeDtypeStruct(bmnc_b.shape, bmnc_b.dtype),
            jax.ShapeDtypeStruct((), iota.dtype),
        )
        value, grad_b, grad_iota = jax.pure_callback(
            functools.partial(evaluate, derivative=True),
            specs,
            *primals,
            vmap_method="sequential",
        )
        db, diota, _, _ = tangents
        return value, jnp.vdot(grad_b, db) + grad_iota * diota

    return distance(bmnc_b, iota, xm_b, xn_b)


def _dudt_spectrum_loss(
    bmnc,
    iota,
    xm,
    xn,
    midpoint,
    increments,
    inverse_middle,
    *,
    n_field_periods,
    n_alpha,
    maximum_at_half_period,
    settings,
):
    residuals = _dudt_residuals(
        midpoint,
        increments,
        inverse_middle,
        _with_maximum_plane(bmnc, xn, n_field_periods, maximum_at_half_period),
        xm,
        xn / n_field_periods,
        iota / n_field_periods,
        settings,
        n_alpha=n_alpha,
    )
    return 0.5 * (jnp.sum(residuals.mismatch**2) + jnp.sum(residuals.hinge**2))


_dudt_spectrum_gradient = jax.jit(
    jax.grad(_dudt_spectrum_loss, argnums=(0, 1)),
    static_argnames=(
        "n_field_periods",
        "n_alpha",
        "maximum_at_half_period",
        "settings",
    ),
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


def _fit_n_alpha(
    settings: QIDistanceSettings,
    n_map_modes: int,
    xm_b: Int[np.ndarray, " n_modes"] | Int[jax.Array, " n_modes"],
) -> int:
    # A periodic endpoint is repeated and the Nyquist sine vanishes on the grid.
    n_alpha = max(settings.n_alpha, 2 * n_map_modes + 2)
    if settings.resolve_boozer_poloidal_modes:
        n_alpha = max(n_alpha, 2 * int(np.max(np.abs(xm_b))) + 2)
    return n_alpha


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


def _field_residuals(
    bmnc_b: Float[jax.Array, " n_modes"],
    iota: Float[jax.Array, ""] | float,
    b_min: Float[jax.Array, ""] | float,
    b_max: Float[jax.Array, ""] | float,
    midpoint_modes: Float[jax.Array, "n_eta_modes n_alpha_modes"],
    well_fractions: Float[jax.Array, " n_well_modes"],
    *,
    field: DudtQIField,
    xm_b: Int[np.ndarray, " n_modes"] | Int[jax.Array, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"] | Int[jax.Array, " n_modes"],
    settings: QIDistanceSettings,
) -> QIDistanceResiduals:
    """The residuals of the spectrum against `field`'s plane and map representation
    with the given extrema and shape, which the callers either hold or vary."""
    bounded_margin = (
        settings.mapping_jacobian_margin
        if settings.jacobian_penalty == "by_construction"
        else None
    )
    if field.bounded_slope_margin != bounded_margin:
        raise ValueError("The settings must match the field's map representation.")
    middle = 0.5 * (b_min + b_max)
    relative_amplitude = 0.5 * (b_max - b_min) / middle
    nfp = field.n_field_periods
    return _dudt_residuals(
        midpoint_modes,
        relative_amplitude * well_fractions,
        1.0 / middle,
        _with_maximum_plane(bmnc_b, xn_b, nfp, field.maximum_at_half_period),
        jnp.asarray(xm_b),
        jnp.asarray(xn_b) / nfp,
        iota / nfp,
        settings,
        n_alpha=_fit_n_alpha(settings, midpoint_modes.shape[1], xm_b),
    )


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


def _hinge_scale(
    settings: QIDistanceSettings, n_alpha: int, n_eta: int
) -> Float[jax.Array, "n_alpha n_eta"]:
    weights = jnp.outer(_trapezoid_weights(n_alpha), _trapezoid_weights(n_eta))
    return settings.hinge_width * jnp.sqrt(
        settings.mapping_jacobian_weight * weights / weights.sum()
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

    def __init__(self, fun: _ArrayFunction, jac: _ArrayFunction) -> None:
        self._fun = fun
        self._jac = jac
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


def _minimize_residuals(
    fun: _ArrayFunction,
    initial: np.ndarray,
    *,
    jac: _ArrayFunction,
    bounds: tuple[np.ndarray, np.ndarray],
    constraint: scipy.optimize.LinearConstraint | None,
    settings: QIDistanceSettings,
    max_nfev: int,
) -> scipy.optimize.OptimizeResult:
    """Run SLSQP and adapt its diagnostics to the least-squares fit."""
    objective = _LeastSquaresObjective(fun, jac)
    scale = np.ones_like(initial)
    solver_constraint = constraint
    # Balance Gauss–Newton curvature while limiting steps in weak directions.
    norms = np.linalg.norm(objective.jacobian(initial), axis=0)
    np.divide(1.0, np.maximum(norms, 1e-3), out=scale, where=norms > 0.0)
    if constraint is not None:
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
    gradient = objective.gradient(result.x)
    success = result.success
    if constraint is not None:
        constraint_rows = np.asarray(constraint.A)
        slack = constraint_rows @ result.x - constraint.lb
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
        cost=result.fun,
        grad=gradient,
        nfev=result.nfev,
        # SLSQP reports an exhausted iteration budget as status 9.
        status=1 if success else (0 if result.status == 9 else -1),
    )


def _fit_constraint_multipliers(
    variables: np.ndarray,
    gradient: np.ndarray,
    slack: np.ndarray,
    constraint_rows: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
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


def _numpy_call(shape: Float[np.ndarray, " n_shape"], *, function) -> np.ndarray:
    return np.asarray(function(jnp.asarray(shape)))


def _with_maximum_plane(
    bmnc_b: Float[jax.Array, " n_modes"],
    xn_b: Int[np.ndarray, " n_modes"] | Int[jax.Array, " n_modes"],
    n_field_periods: int,
    maximum_at_half_period: bool,
) -> Float[jax.Array, " n_modes"]:
    """The spectrum shifted by half a field period when the field's maximum is on
    `phi_B = pi / n_fp`, where the construction, which puts it on `phi_B = 0`, can fit
    it. The shift flips the sign of the odd harmonics `n / n_fp`, so both planes
    share the compiled solve."""
    if not maximum_at_half_period:
        return bmnc_b
    odd = (jnp.asarray(xn_b) // n_field_periods) % 2 == 1
    return jnp.where(odd, -bmnc_b, bmnc_b)


def _trapezoid_weights(n_points: int) -> jax.Array:
    """The weights `w` with `w @ f` the trapezoidal rule of `f` on `[0, 1]`."""
    return jnp.full(n_points, 1.0 / (n_points - 1)).at[jnp.array([0, -1])].multiply(0.5)
