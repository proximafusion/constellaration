"""Constrained design optimization with VMEC adjoints and SciPy SLSQP."""

from collections.abc import Callable, Iterable
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize

from constellaration import differentiable_forward_model, forward_model, problems
from constellaration.geometry import surface_rz_fourier
from constellaration.optimization import settings as optimization_settings
from constellaration.utils import pytree


def symmetric_bounds(
    x0: Iterable[float], half_width: float | None
) -> list[tuple[float, float]] | None:
    """Build symmetric bounds around x0, or return None for an unbounded problem."""
    if half_width is None:
        return None
    return [(x - half_width, x + half_width) for x in x0]


def run(
    initial: problems.Design,
    settings: optimization_settings.OptimizationSettings,
    objective_constraints: Callable[
        [forward_model.ConstellarationMetrics], tuple[float | jax.Array, jax.Array]
    ],
) -> tuple[problems.Design, optimize.OptimizeResult]:
    """Optimize the boundary and, when provided, the pressure profile.

    Axis pressure varies in scaled log coordinates, and the gradient logits vary
    in scaled linear coordinates. The profile degree and flux prescription are
    unchanged. Designs without a pressure profile vary only the boundary.

    ``objective_constraints`` returns a minimization objective and signed
    inequality residuals, with nonpositive values denoting feasibility.
    SLSQP uses a fixed objective scale targeting an initial magnitude of 1e-2;
    the returned regularized objective and gradient use the original units.
    With SciPy's ``disp`` option, log the initial, accepted and final iterates.
    """
    optimizer = settings.optimizer_settings
    if not isinstance(optimizer, optimization_settings.ScipyMinimizeSettings) or (
        optimizer.method != "SLSQP"
    ):
        raise ValueError("The adjoint runner requires SciPy SLSQP settings")

    boundary = surface_rz_fourier.set_max_mode_numbers(
        initial.boundary, settings.max_poloidal_mode, settings.max_toroidal_mode
    )
    mask = surface_rz_fourier.build_mask(
        boundary, settings.max_poloidal_mode, settings.max_toroidal_mode
    )
    coefficients, unpack = pytree.mask_and_ravel(boundary, mask)
    spectrum_scale = surface_rz_fourier.compute_infinity_norm_spectrum_scaling_fun(
        boundary.poloidal_modes.flatten(),
        boundary.toroidal_modes.flatten(),
        settings.infinity_norm_spectrum_scaling,
    ).reshape(boundary.poloidal_modes.shape)
    scale = jnp.concatenate((spectrum_scale[mask.r_cos], spectrum_scale[mask.z_sin]))
    model = differentiable_forward_model.make_forward_model(
        initial.model_copy(update={"boundary": boundary}),
        settings.forward_model_settings,
    )

    pressure = initial.pressure
    n_boundary = coefficients.size

    def design_at(x):
        trial_pressure = pressure
        if pressure is not None:
            axis_pressure = pressure.axis_pressure * jnp.exp(
                settings.log_axis_pressure_scaling * x[-1]
            )
            gradient_logits = jnp.asarray(pressure.gradient_logits) + (
                settings.pressure_gradient_logits_scaling * x[n_boundary:-1]
            )
            trial_pressure = pressure.model_copy(
                update={
                    "axis_pressure": axis_pressure,
                    "gradient_logits": tuple(gradient_logits),
                }
            )
        return initial.model_copy(
            update={
                "boundary": unpack(x[:n_boundary] * scale),
                "pressure": trial_pressure,
            }
        )

    width_weight = settings.spectral_width_weight
    display = optimizer.options.get("disp", False)

    @jax.jit
    def values(x):
        design = design_at(x)
        objective, constraints = objective_constraints(model(design))
        regularized = objective
        if width_weight:
            regularized += width_weight * surface_rz_fourier.spectral_width(
                (design.boundary.r_cos, design.boundary.z_sin), normalize=False
            )
        return jnp.concatenate((jnp.atleast_1d(regularized), constraints)), objective

    @jax.jit
    def jacobian(pullback, cotangents):
        return jax.vmap(lambda cotangent: pullback(cotangent)[0])(cotangents)

    n_constraints = 0
    last_evaluation = None
    accepted = None
    last_reported = None
    reported_steps = 0

    # SciPy asks for the objective and constraints separately at the same point.
    @lru_cache(maxsize=1)
    def evaluate(x):
        nonlocal last_evaluation
        point = jnp.asarray(x)
        try:
            y, pullback, objective = jax.vjp(values, point, has_aux=True)
        except Exception as error:
            print(f"SLSQP evaluation failed: {error}", flush=True)
            failed_values = jnp.ones(1 + n_constraints, dtype=point.dtype)
            return failed_values.at[0].set(jnp.nan), None, None
        if display:
            last_evaluation = (x, y, objective)
        return y, pullback, objective

    @lru_cache(maxsize=1)
    def derivative(x):
        y, pullback, objective = evaluate(x)
        if pullback is None:
            grad = np.full((y.size, len(x)), np.nan, dtype=y.dtype)
        else:
            grad = np.asarray(jacobian(pullback, jnp.eye(y.size, dtype=y.dtype)))
        return grad, y, objective

    def constraint_jacobian(x):
        nonlocal accepted
        key = tuple(x)
        grad, y, objective = derivative(key)
        if display:
            # SLSQP's callback may receive the next line-search trial. The
            # constraint Jacobian is evaluated at the last accepted iterate.
            accepted = (key, y, objective)
        return -grad[1:]

    def report(label, snapshot=None, *, final_objective=None):
        if snapshot is not None and snapshot[2] is not None:
            _, y, objective = snapshot
            constraints = np.asarray(y[1:])
            violations = np.where(
                np.isfinite(constraints), np.maximum(constraints, 0), np.inf
            )
            details = (
                f"objective={float(objective): .6e}  "
                f"max_violation={violations.max(initial=0):.3e}"
            )
        elif final_objective is not None:
            details = (
                f"regularized_objective={final_objective: .6e}  "
                "constraint diagnostics unavailable"
            )
        else:
            details = "diagnostics unavailable"
        print(f"SLSQP | {label:<12} | {details}", flush=True)

    def callback(_trial_x):
        nonlocal last_reported, reported_steps
        if accepted is not None and accepted[0] != last_reported:
            last_reported = accepted[0]
            reported_steps += 1
            report(f"accepted {reported_steps}", accepted)

    x0 = np.asarray(coefficients / scale)
    if pressure is not None:
        x0 = np.concatenate((x0, np.zeros(1 + len(pressure.gradient_logits))))
    initial_values, _, _ = evaluate(tuple(x0))
    n_constraints = initial_values.size - 1
    magnitude = abs(float(initial_values[0]))
    if not np.isfinite(magnitude):
        raise ValueError("The initial SLSQP objective must be finite")
    objective_scale = 1e-2 / magnitude if magnitude > np.finfo(float).eps else 1.0
    if display:
        last_reported = tuple(x0)
        report("initial", last_evaluation)

    result = optimize.minimize(
        fun=lambda x: objective_scale * float(evaluate(tuple(x))[0][0]),
        jac=lambda x: objective_scale * derivative(tuple(x))[0][0],
        x0=x0,
        method=optimizer.method,
        constraints={
            "type": "ineq",
            "fun": lambda x: -np.asarray(evaluate(tuple(x))[0][1:]),
            "jac": constraint_jacobian,
        },
        callback=callback if display else None,
        options=optimizer.options,
        bounds=symmetric_bounds(x0, optimizer.bounds_half_width),
    )
    result.fun /= objective_scale
    if result.get("jac") is not None:
        result.jac = result.jac / objective_scale
    result.objective_scale = objective_scale
    if display:
        key = tuple(result.x)
        final = next(
            (s for s in (last_evaluation, accepted) if s is not None and s[0] == key),
            None,
        )
        report("final", final, final_objective=result.fun)
    return design_at(jnp.asarray(result.x)), result
