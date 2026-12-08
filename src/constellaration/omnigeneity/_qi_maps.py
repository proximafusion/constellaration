"""Single-well maps expressed in straight field-line coordinates."""

from typing import NamedTuple

import interpax
import jax
import jax.numpy as jnp
from jaxtyping import Float, Int


class Branch(NamedTuple):
    x: Float[jax.Array, "n_alpha n_eta"]
    jacobian: Float[jax.Array, "n_alpha n_eta"]


def bounded_landreman_branch(
    level: Float[jax.Array, " n_eta"],
    alpha: Float[jax.Array, " n_alpha"],
    d_modes: Float[jax.Array, " n_d_modes"],
    s_modes: Float[jax.Array, "n_s_eta n_s_alpha"],
    margin: float,
) -> Branch:
    """Integrate the inward slope from maximum to minimum in normalized level."""
    n_s_eta, n_s_alpha = s_modes.shape
    n_knots = max(d_modes.size + 2, 2 * n_s_eta + 1)
    knots = jnp.linspace(0.0, jnp.pi, n_knots)
    hats, integral, totals = _linear_hat_basis(level, n_knots)
    harmonics = jnp.arange(1, d_modes.size + 1)
    rate = jax.nn.softmax(-jnp.cos(knots[:, None] * harmonics) @ (harmonics * d_modes))
    rate = 2.0 * (1.0 - margin) * rate / (totals @ rate)
    # Equal inward slopes at the extrema match the curvatures of both branches.
    taper = jnp.sin(knots).at[jnp.array([0, -1])].set(0.0)
    eta_modes = taper[:, None] * jnp.cos(knots[:, None] * jnp.arange(n_s_eta))
    alpha_modes = jnp.sin(alpha[:, None] * jnp.arange(1, n_s_alpha + 1))
    split = jax.nn.sigmoid(alpha_modes @ (eta_modes @ s_modes).T)
    left_rate = split * rate
    return Branch(
        x=jnp.pi * (margin * level + left_rate @ integral.T),
        jacobian=margin + left_rate @ hats.T,
    )


class DudtMidpointBasis(NamedTuple):
    alpha: jax.Array
    position: jax.Array
    slope: jax.Array


def dudt_map(
    level: Float[jax.Array, " n_eta"],
    alpha: Float[jax.Array, " n_alpha"],
    midpoint_modes: Float[jax.Array, "n_eta_modes n_alpha_modes"],
    slope_limit: float | None,
) -> Branch:
    """Evaluate Dudt's Fourier h map with signed level in [-1, 1]."""
    basis = dudt_midpoint_basis(level, alpha, midpoint_modes.shape)
    if slope_limit is not None:
        harmonics = jnp.arange(1, midpoint_modes.shape[0] + 1)
        slope_modes = 0.5 * harmonics[:, None] * midpoint_modes
        # Cauchy-Schwarz bounds the slope perturbation over both angles.
        ratio_squared = midpoint_modes.size * jnp.sum((slope_modes / slope_limit) ** 2)
        midpoint_modes = midpoint_modes / jnp.sqrt(1.0 + ratio_squared)
    alpha_modes = basis.alpha @ midpoint_modes.T
    return Branch(
        x=jnp.pi * (1.0 + level) + alpha_modes @ basis.position.T,
        jacobian=1.0 + alpha_modes @ basis.slope.T,
    )


def dudt_midpoint_basis(
    level: Float[jax.Array, " n_eta"],
    alpha: Float[jax.Array, " n_alpha"],
    shape: tuple[int, ...],
) -> DudtMidpointBasis:
    """Evaluate the Fourier midpoint and its normalized derivative."""
    n_eta_modes, n_alpha_modes = shape
    harmonics = jnp.arange(1, n_eta_modes + 1)
    phase = (0.5 * jnp.pi) * level[:, None] * harmonics
    # The constant Fourier term pins both maximum contours to their planes.
    position = jnp.cos(phase) - jnp.cos(0.5 * jnp.pi * harmonics)
    return DudtMidpointBasis(
        alpha=jnp.sin(alpha[:, None] * jnp.arange(1, n_alpha_modes + 1)),
        position=position,
        slope=-0.5 * harmonics * jnp.sin(phase),
    )


def dudt_well_profile(
    width: Float[jax.Array, " n_eta"],
    increments: Float[jax.Array, " n_increments"],
) -> Float[jax.Array, " n_eta"]:
    """Evaluate the original zero-end-slope monotone cubic on uniform knots."""
    n_intervals = increments.size
    depths = 2.0 * jnp.concatenate(
        (jnp.zeros_like(increments[:1]), jnp.cumsum(increments))
    )
    knots = jnp.linspace(0.0, 1.0, n_intervals + 1)
    # The uniform-knot harmonic mean stays finite when both increments vanish.
    left, right = increments[:-1], increments[1:]
    total = left + right
    safe_total = jnp.where(total != 0.0, total, 1.0)
    slopes = (4.0 * n_intervals) * left * (right / safe_total)
    derivatives = jnp.pad(slopes, (1, 1))
    return interpax.interp1d(width, knots, depths, method="monotonic-0", fx=derivatives)


def field_along_boozer_lines(
    x: Float[jax.Array, "n_alpha n_eta"],
    alpha: Float[jax.Array, " n_alpha"],
    xm: Int[jax.Array, " n_modes"],
    toroidal_modes: Float[jax.Array, " n_modes"],
    bmnc: Float[jax.Array, " n_modes"],
    iota_tilde: Float[jax.Array, ""] | float,
) -> Float[jax.Array, "n_alpha n_eta"]:
    """Evaluate the Boozer spectrum along lines labelled at the central plane."""
    origin = (alpha[:, None] - iota_tilde * jnp.pi) * xm
    frequencies = iota_tilde * xm - toroidal_modes
    return _sum_line_harmonics(x, origin, frequencies, bmnc)


class _HatBasis(NamedTuple):
    values: jax.Array
    integral: jax.Array
    totals: jax.Array


def _linear_hat_basis(level: jax.Array, n_knots: int) -> _HatBasis:
    step = 1.0 / (n_knots - 1)
    offset = level[:, None] / step - jnp.arange(n_knots)
    before = jnp.clip(offset + 1.0, 0.0, 1.0)
    after = jnp.clip(offset, 0.0, 1.0)
    integral = step * (0.5 * before**2 + after * (1.0 - 0.5 * after))
    integral = integral.at[:, 0].add(-0.5 * step)
    totals = jnp.full(n_knots, step).at[jnp.array([0, -1])].multiply(0.5)
    return _HatBasis(jnp.maximum(1.0 - jnp.abs(offset), 0.0), integral, totals)


@jax.custom_jvp
def _sum_line_harmonics(
    x: jax.Array,
    origin: jax.Array,
    frequencies: jax.Array,
    bmnc: jax.Array,
) -> jax.Array:
    phase = origin[:, None, :] + x[..., None] * frequencies
    return jnp.sum(jnp.cos(phase) * bmnc, axis=-1)


@_sum_line_harmonics.defjvp
def _sum_line_harmonics_jvp(primals, tangents):
    """Sum the angle derivative over modes before expanding shape tangents."""
    x, origin, frequencies, bmnc = primals
    dx, d_origin, d_frequencies, d_bmnc = tangents
    phase = origin[:, None, :] + x[..., None] * frequencies
    cosine = jnp.cos(phase)
    phase_derivative = -jnp.sin(phase) * bmnc
    value = jnp.sum(cosine * bmnc, axis=-1)
    angle_tangent = jnp.sum(phase_derivative * frequencies, axis=-1) * dx
    spectrum_tangent = jnp.sum(
        phase_derivative * (d_origin[:, None, :] + x[..., None] * d_frequencies)
        + cosine * d_bmnc,
        axis=-1,
    )
    return value, angle_tangent + spectrum_tangent
