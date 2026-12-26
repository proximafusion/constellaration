from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from jax.scipy.special import logsumexp

from constellaration.geometry import radial_profile, surface_utils
from constellaration.mhd import vmec_utils
from constellaration.utils.types import NpOrJaxArray


def minimum_normalized_mercier_criterion(
    equilibrium: vmec_utils.VmecppWOut, temperature: float
) -> jax.Array | None:
    r"""Conservative soft minimum of the normalized Mercier criterion.

    For VMEC's interior full-grid values :math:`x_i=D_{\mathrm{Merc},i}
    \Phi_{\mathrm{edge}}^2`, return :math:`-\tau\log\sum_i e^{-x_i/\tau}`,
    where :math:`\tau` is ``temperature``. This is the log-mean-exp soft
    minimum minus :math:`\tau\log n`; it is no greater than the smallest
    sampled value. It excludes the axis and edge, and does not establish
    stability between grid points. VMEC values near the axis may be unreliable.

    Args:
        equilibrium: VMEC equilibrium supplying DMerc and total toroidal flux.
        temperature: Finite, strictly positive smoothing scale in normalized
            Mercier units. Smaller values approximate the sampled minimum more
            closely.

    Returns:
        The conservative soft minimum, or None if there are no interior samples
        and NaN if any normalized interior value is nonfinite.
    """
    return mercier_soft_minimum(normalized_mercier_profile(equilibrium), temperature)


def normalized_mercier_profile(equilibrium: vmec_utils.VmecppWOut) -> jax.Array:
    """Return all interior full-grid samples of DMerc times edge flux squared."""
    return jnp.asarray(equilibrium.DMerc)[1:-1] * equilibrium.phi[-1] ** 2


def filter_isolated_mercier_dips(profile: jax.Array) -> jax.Array:
    """Smoothly replace isolated negative samples in a normalized Mercier profile.

    If the center is at most ``-margin`` and both neighbors are at least
    ``margin``, its replacement is the mean of the neighbors: the original
    center has zero weight. The quintic gates transition smoothly over the
    margin and do not activate for nonnegative centers or nonpositive neighbors.
    All updates use the original profile. Endpoints and nonfinite samples are
    preserved, and a nonfinite neighbor prevents replacement.

    The margin is fixed at 1e-3 in normalized Mercier units. The filter is
    JIT-compatible and twice continuously differentiable in the finite
    profile. It is a heuristic, not a Mercier stability certificate.
    """
    margin = 1e-3
    profile = jnp.asarray(profile)
    if profile.ndim != 1:
        raise ValueError("Expected a one-dimensional Mercier profile.")
    if profile.size < 3:
        return profile

    def gate(values: jax.Array) -> jax.Array:
        t = jnp.clip(values, 0, margin) / margin
        return t**3 * (10 + t * (-15 + 6 * t))

    finite = jnp.isfinite(profile)
    values = jnp.where(finite, profile, 0.0)
    left, center, right = values[:-2], values[1:-1], values[2:]
    weight = gate(-center) * gate(left) * gate(right)
    filtered = (1 - weight) * center + weight * (0.5 * left + 0.5 * right)
    return jnp.concatenate(
        (profile[:1], jnp.where(finite[1:-1], filtered, profile[1:-1]), profile[-1:])
    )


def mercier_soft_minimum(values: jax.Array, temperature: float) -> jax.Array | None:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not values.size:
        return None
    minimum = -temperature * logsumexp(-values / temperature)
    return jnp.where(jnp.all(jnp.isfinite(values)), minimum, jnp.nan)


def beta_peaking_factor(equilibrium: vmec_utils.VmecppWOut) -> jax.Array | None:
    r"""Return axis beta divided by VMEC's volume-averaged beta.

    VMEC's ``beta_vol`` is a surface-averaged beta on a half grid with a
    padding value at index zero. Following VMEC, axis beta is linearly
    extrapolated as :math:`1.5\,\beta_1-0.5\,\beta_2` from the first two
    physical half-grid values. This is beta peaking, not pressure peaking.

    Args:
        equilibrium: VMEC equilibrium supplying `beta_vol` and `betatotal`.

    Returns:
        The dimensionless ratio, or None with fewer than two half-grid samples.
        Returns NaN for invalid total or axis beta.
    """
    beta = jnp.asarray(equilibrium.betatotal)
    profile = equilibrium.beta_vol
    if len(profile) < 3:
        return None
    axis = 1.5 * profile[1] - 0.5 * profile[2]
    valid = jnp.isfinite(beta) & (beta > 0) & jnp.isfinite(axis)
    return jnp.where(valid, axis / jnp.where(valid, beta, 1), jnp.nan)


def vacuum_well(
    equilibrium: vmec_utils.VmecppWOut,
) -> jax.Array:
    r"""Computes a single number that summarizes the vacuum magnetic well, given by the
    formula below.

    This function reproduces the `vacuum_well` function in Simsopt.

    The vacuum well is defined as:

    .. math::

        W = \frac{\partial_s V(s=0) - \partial_s V(s=1)}{\partial_s V(s=0)}

    where :math:`V` is the volume enclosed by the flux surface, and :math:`s` is the
    normalized toroidal flux. Positive values of :math:`W` are favorable for stability
    to interchange modes. This formula for :math:`W` is motivated by the fact that
    :math:`\tilde{W} = \frac{d^2 V}{d s^2} < 0` is favorable for stability. Integrating
    over :math:`\tilde{W}` from 0 to 1 and normalizing gives the above formula
    for :math:`W`.
    """

    # gmnc are the Fourier coefficients of the Jacobian in VMEC coordinates.
    # In VMEC, the radial derivative of the volume is (2pi)^2 * |g^{1/2}|.
    d_volume_d_s = 4 * np.pi * np.pi * jnp.abs(equilibrium.gmnc[0, 1:])

    # Extrapolate linearly to the magnetic axis and the LCFS.
    d_volume_d_s_at_magnetic_axis = 1.5 * d_volume_d_s[0] - 0.5 * d_volume_d_s[1]
    d_volume_d_s_at_lcfs = 1.5 * d_volume_d_s[-1] - 0.5 * d_volume_d_s[-2]

    return (
        d_volume_d_s_at_magnetic_axis - d_volume_d_s_at_lcfs
    ) / d_volume_d_s_at_magnetic_axis


def magnetic_mirror_ratio(
    equilibrium: vmec_utils.VmecppWOut,
    temperature: float = 1e-3,
) -> radial_profile.InterpolatedRadialProfile:
    """Mirror ratio (max - min) / (max + min) of |B| on the full grid, including the
    axis and edge.

    Args:
        equilibrium: The equilibrium whose |B| is sampled.
        temperature: Log-sum-exp smoothing of the extrema, relative to each
            surface's mean |B|. The smoothed extrema are exact for a constant field
            and bound the sampled range from the inside, so the smoothed ratio is
            not a conservative upper bound. Zero takes the sampled extrema exactly,
            which is not differentiable where the extremal grid point changes.

    Returns:
        The mirror ratio on the full radial grid.
    """
    field = _magnetic_field_strength_nyquist_resolution(equilibrium)
    axes = (1, 2)
    rho = jnp.sqrt(jnp.linspace(0, 1, field.shape[0]))
    if temperature == 0.0:
        maximum, minimum = field.max(axis=axes), field.min(axis=axes)
        return radial_profile.InterpolatedRadialProfile.model_construct(
            rho=rho, values=(maximum - minimum) / (maximum + minimum)
        )
    mean = field.mean(axis=axes, keepdims=True)
    scaled = (field - mean) / (temperature * mean)
    log_count = jnp.log(jnp.asarray(field.shape[1] * field.shape[2], dtype=field.dtype))
    # Center and normalize by the mean; add the unit offset back in the sum.
    high = temperature * (logsumexp(scaled, axis=axes) - log_count)
    low = -temperature * (logsumexp(-scaled, axis=axes) - log_count)
    return radial_profile.InterpolatedRadialProfile.model_construct(
        rho=rho, values=(high - low) / (2 + high + low)
    )


def _magnetic_field_strength_nyquist_resolution(
    equilibrium: vmec_utils.VmecppWOut,
) -> jax.Array:
    if equilibrium.lasym:
        raise NotImplementedError("Only stellarator-symmetric fields are supported")
    (
        ntheta,
        nphi,
    ) = surface_utils.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(
        equilibrium.mpol, equilibrium.ntor
    )
    theta = np.linspace(0, 2 * np.pi, ntheta)
    phi = np.linspace(0, np.pi / equilibrium.nfp, nphi)
    m, im = np.unique(equilibrium.xm_nyq, return_inverse=True)
    n, inn = np.unique(equilibrium.xn_nyq, return_inverse=True)
    theta_phase = jnp.asarray(theta[:, None]) * m
    phi_phase = jnp.asarray(phi[:, None]) * n
    b = jnp.asarray(equilibrium.bmnc)
    full = jnp.concatenate(
        (
            1.5 * b[:, 1:2] - 0.5 * b[:, 2:3],
            (b[:, 1:-1] + b[:, 2:]) / 2,
            1.5 * b[:, -1:] - 0.5 * b[:, -2:-1],
        ),
        axis=1,
    )
    # Contract each angle separately instead of forming a (theta, phi, mode) basis.
    coefficients = jnp.zeros((b.shape[1], m.size, n.size), dtype=b.dtype)
    coefficients = coefficients.at[:, im, inn].set(full.T)
    return (jnp.cos(theta_phase) @ coefficients) @ jnp.cos(phi_phase).T + (
        jnp.sin(theta_phase) @ coefficients
    ) @ jnp.sin(phi_phase).T


def normalized_magnetic_gradient_scale_length(
    equilibrium: vmec_utils.VmecppWOut,
    theta_phi: jt.Float[NpOrJaxArray, "n_poloidal_points n_toroidal_points 2"],
) -> jax.Array:
    """Evaluate sqrt(2) |B| / (a ||∇B||_F) on the boundary grid.

    The radial jets and the Fourier Jacobian use the same extrapolation as the
    reporting metric. Angular and Cartesian derivatives are obtained by AD.
    """
    length = _edge_gradient_length(_edge_gradient_inputs(equilibrium))
    return jax.vmap(length)(jnp.asarray(theta_phi).reshape(-1, 2)).reshape(
        theta_phi.shape[:-1]
    )


def minimum_normalized_magnetic_gradient_scale_length(
    equilibrium: vmec_utils.VmecppWOut,
    theta_phi: jt.Float[NpOrJaxArray, "n_poloidal_points n_toroidal_points 2"],
) -> jax.Array:
    """Estimate the edge gradient-length minimum with adaptive Newton refinement.

    Use the lowest grid sample to seed a local search. Return the value at
    the refined point, or NaN if refinement fails. At an isolated minimum,
    the envelope derivative holds the refined angles fixed.
    """
    return _edge_minimum(
        _edge_gradient_inputs(equilibrium), jnp.asarray(theta_phi).reshape(-1, 2)
    )


class _EdgeGradientInputs(NamedTuple):
    rmnc: jax.Array
    zmns: jax.Array
    bsupumnc: jax.Array
    bsupvmnc: jax.Array
    bmnc: jax.Array
    gmnc: jax.Array
    xm: jax.Array
    xn: jax.Array
    xm_nyq: jax.Array
    xn_nyq: jax.Array
    Aminor_p: jax.Array


def _edge_gradient_inputs(equilibrium: vmec_utils.VmecppWOut) -> _EdgeGradientInputs:
    return _EdgeGradientInputs(
        *(
            jnp.asarray(getattr(equilibrium, name))
            for name in _EdgeGradientInputs._fields
        )
    )


@jax.jit
def _edge_minimum(data: _EdgeGradientInputs, grid: jax.Array) -> jax.Array:
    return _refined_minimum(_edge_gradient_length(data), grid)


def _refined_minimum(
    length: Callable[[jax.Array], jax.Array], grid: jax.Array
) -> jax.Array:
    values = jax.vmap(length)(grid)
    angles = _refine_minimum(length, grid[jnp.argmin(values)])
    # The envelope derivative holds the angles fixed at a stationary point.
    value = length(jax.lax.stop_gradient(angles))
    return jax.lax.select(
        jnp.any(jnp.isnan(values)), jnp.full_like(value, jnp.nan), value
    )


def _refine_minimum(
    length: Callable[[jax.Array], jax.Array], seed: jax.Array
) -> jax.Array:
    value_and_grad = jax.value_and_grad(length)
    hessian = jax.hessian(length)
    eps = jnp.finfo(seed.dtype).eps
    angle_tolerance = float(np.sqrt(eps))
    gradient_tolerance = max(1e-6, angle_tolerance)

    def converged(value, gradient):
        return jnp.linalg.norm(gradient, ord=jnp.inf) <= gradient_tolerance * jnp.abs(
            value
        )

    def searching(state):
        _, value, _, radius, done = state
        return (radius > angle_tolerance) & jnp.isfinite(value) & ~done

    def step(state):
        angles, value, gradient, radius, _ = state
        curvature = hessian(angles)
        positive = (curvature[0, 0] > 0) & (jnp.linalg.det(curvature) > 0)
        direction = jax.lax.cond(
            positive, lambda: jnp.linalg.solve(curvature, gradient), lambda: gradient
        )
        step_norm = jnp.linalg.norm(direction)
        # In a narrow minimum the value can round off before the slope does.
        small_step = positive & (step_norm <= angle_tolerance)
        trial = angles - direction / jnp.maximum(1, step_norm / radius)
        trial_value, trial_gradient = value_and_grad(trial)
        improves = jnp.isfinite(trial_value) & (
            trial_value < value - eps * jnp.abs(value)
        )
        return jax.lax.cond(
            improves,
            lambda: (
                trial,
                trial_value,
                trial_gradient,
                jnp.minimum(1, 2 * radius),
                small_step | converged(trial_value, trial_gradient),
            ),
            lambda: (angles, value, gradient, radius / 2, small_step),
        )

    value, gradient = value_and_grad(seed)
    angles, value, _, _, done = jax.lax.while_loop(
        searching,
        step,
        (seed, value, gradient, jnp.ones_like(value), converged(value, gradient)),
    )
    return jax.lax.select(
        done & jnp.isfinite(value), angles, jnp.full_like(angles, jnp.nan)
    )


def _edge_gradient_length(
    data: _EdgeGradientInputs,
) -> Callable[[jax.Array], jax.Array]:
    ns = data.rmnc.shape[1]
    ds = 1 / (ns - 1)
    m, n = data.xm, data.xn
    mn, nn = data.xm_nyq, data.xn_nyq

    def full_jet(coeff):
        return coeff[:, -1], coeff[:, -4:] @ jnp.array([-1 / 3, 1.5, -3, 11 / 6]) / ds

    def half_value(coeff):
        return coeff[:, -3:] @ jnp.array([1 / 4, -1.0, 7 / 4])

    def half_jet(coeff):
        derivative = coeff[:, -4:] @ jnp.array([-1 / 8, 11 / 8, -27 / 8, 17 / 8]) / ds
        return half_value(coeff), derivative

    r, dr = full_jet(data.rmnc)
    z, dz = full_jet(data.zmns)
    bu, dbu = half_jet(data.bsupumnc)
    bv, dbv = half_jet(data.bsupvmnc)
    mod_b = half_value(data.bmnc)
    jac = half_value(data.gmnc)

    def position(q):
        offset, t, p = q
        phase = m * t - n * p
        radius = (r + offset * dr) @ jnp.cos(phase)
        height = (z + offset * dz) @ jnp.sin(phase)
        return jnp.array([radius * jnp.cos(p), radius * jnp.sin(p), height])

    basis = jax.jacfwd(position)

    def field(q):
        offset, t, p = q
        cos = jnp.cos(mn * t - nn * p)
        contravariant = jnp.array(
            [0, (bu + offset * dbu) @ cos, (bv + offset * dbv) @ cos]
        )
        return basis(q) @ contravariant

    def length(angles: jax.Array) -> jax.Array:
        t, p = angles
        q = jnp.array([0, t, p])
        e_s, e_theta, e_phi = basis(q).T
        cos = jnp.cos(mn * t - nn * p)
        volume_jacobian = jac @ cos
        radius = r @ jnp.cos(m * t - n * p)
        gradients = jnp.stack(
            (
                jnp.cross(e_theta, e_phi) / volume_jacobian,
                jnp.cross(e_phi, e_s) / volume_jacobian,
                jnp.array([-jnp.sin(p), jnp.cos(p), 0]) / radius,
            )
        )
        grad_b = jax.jacfwd(field)(q) @ gradients
        return jnp.sqrt(2) * (mod_b @ cos) / (data.Aminor_p * jnp.linalg.norm(grad_b))

    return length
