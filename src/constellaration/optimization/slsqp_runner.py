"""Constrained design optimization with VMEC adjoints and SciPy SLSQP."""

from collections.abc import Callable, Iterable
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize

from constellaration import differentiable_forward_model, forward_model, problems
from constellaration.geometry import spectral_condensation, surface_rz_fourier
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

    @jax.jit
    def values(x):
        design = design_at(x)
        objective, constraints = objective_constraints(model(design))
        if width_weight:
            width = spectral_condensation.unnormalized_spectral_width(design.boundary)
            objective = objective + width_weight * width
        return jnp.concatenate((jnp.atleast_1d(objective), constraints))

    @jax.jit
    def jacobian(pullback, cotangents):
        return jax.vmap(lambda cotangent: pullback(cotangent)[0])(cotangents)

    n_constraints = 0

    # SciPy asks for the objective and constraints separately at the same point.
    @lru_cache(maxsize=1)
    def evaluate(x):
        point = jnp.asarray(x)
        try:
            return jax.vjp(values, point)
        except RuntimeError as error:
            if "VMEC++ did not converge" not in str(error):
                raise
            # Mark a failed equilibrium as infeasible without hiding other errors.
            failed_values = jnp.ones(1 + n_constraints, dtype=point.dtype)
            return failed_values.at[0].set(jnp.nan), None

    @lru_cache(maxsize=1)
    def derivative(x):
        y, pullback = evaluate(x)
        if pullback is None:
            return np.full((y.size, len(x)), np.nan, dtype=y.dtype)
        return np.asarray(jacobian(pullback, jnp.eye(y.size, dtype=y.dtype)))

    x0 = np.asarray(coefficients / scale)
    if pressure is not None:
        x0 = np.concatenate((x0, np.zeros(1 + len(pressure.gradient_logits))))
    initial_values, _ = evaluate(tuple(x0))
    n_constraints = initial_values.size - 1
    magnitude = abs(float(initial_values[0]))
    if not np.isfinite(magnitude):
        raise ValueError("The initial SLSQP objective must be finite")
    objective_scale = 1e-2 / magnitude if magnitude > np.finfo(float).eps else 1.0

    result = optimize.minimize(
        fun=lambda x: objective_scale * float(evaluate(tuple(x))[0][0]),
        jac=lambda x: objective_scale * derivative(tuple(x))[0],
        x0=x0,
        method=optimizer.method,
        constraints={
            "type": "ineq",
            "fun": lambda x: -np.asarray(evaluate(tuple(x))[0][1:]),
            "jac": lambda x: -derivative(tuple(x))[1:],
        },
        options=optimizer.options,
        bounds=symmetric_bounds(x0, optimizer.bounds_half_width),
    )
    result.fun /= objective_scale
    if result.get("jac") is not None:
        result.jac = result.jac / objective_scale
    result.objective_scale = objective_scale
    return design_at(jnp.asarray(result.x)), result
