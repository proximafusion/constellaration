"""Nemov or Velasco Γ_c on VMEC flux surfaces.

Uses the public DESC drift formulations in PEST coordinates
and its JAX ``Bounce1D`` quadrature. Derivatives are local to the sampled
complete wells; a well entering or leaving a finite trace can cause a jump.
Compare Velasco values at a fixed trace length because of the secular shear term.
"""

import math
from collections.abc import Callable
from typing import Annotated, cast

import jax
import jax.numpy as jnp
import numpy as np
import pydantic

from constellaration.mhd import vmec_radial, vmec_utils

_EXTREMA_RTOL = 1e-4


class GammaCSettings(pydantic.BaseModel, frozen=True):
    """Flux surfaces, trace resolution and quadrature for the confinement proxy."""

    gamma_c_surfaces: tuple[Annotated[float, pydantic.Field(gt=0, le=1)], ...] = (
        pydantic.Field(default=(0.25,), min_length=1)
    )
    """Normalized toroidal-flux surface labels in (0, 1]."""

    Nemov: bool = True
    """Use Nemov's drift ratio; False selects Velasco et al. (2021), as in DESC."""

    n_field_lines: int = pydantic.Field(default=32, ge=1)
    n_toroidal_transits: int = pydantic.Field(default=1, ge=1)
    n_toroidal_points: int = pydantic.Field(default=128, ge=16)
    """Intervals per full toroidal transit, as recommended by DESC Bounce1D."""
    n_pitch_angles: int = pydantic.Field(default=32, ge=2)
    n_bounce_quadrature_points: int = pydantic.Field(default=32, ge=4)
    n_extrema_points: int = pydantic.Field(default=96, ge=16)
    max_wells_per_transit: int = pydantic.Field(default=16, ge=1)


def make_gamma_c(
    equilibrium: vmec_utils.VmecppWOut,
    settings: GammaCSettings = GammaCSettings(),
) -> tuple[np.ndarray, Callable[[vmec_utils.VmecppWOut], jax.Array]]:
    """Prepare a float64 JIT/grad-ready VMEC wout → Γ_c profile.

    Returns ``(s, evaluate)`` for the normalized toroidal-flux labels in
    ``settings.gamma_c_surfaces``. Pass wouts with the same mode layout and radial grid.
    At the edge, half-grid quantities use one-sided cubic extrapolation.
    Soft extrema use a relative field tolerance of 1e-4. Changes in complete
    bounce-well topology remain nonsmooth. Evaluate with JAX x64 enabled.
    Invalid PEST traces or well overflow yield NaN on the affected surface.
    VMEC's geometry, stream function and iota are interpolated on their native
    radial grids. The field is reconstructed as ∇ψ × ∇α, with ψ = Φ/(2π).
    """
    from desc.grid import Grid
    from desc.integrals.bounce_integral import Bounce1D
    from desc.integrals.quad_utils import automorphism_sin, grad_automorphism_sin
    from desc.utils import safediv

    if equilibrium.lasym:
        raise NotImplementedError("Gamma_c requires stellarator symmetry")
    if equilibrium.ns < 5:
        raise ValueError("Gamma_c needs at least five VMEC radial points")
    s = np.asarray(settings.gamma_c_surfaces)
    alpha = jnp.linspace(0, 2 * jnp.pi, settings.n_field_lines, endpoint=False)
    n_intervals = settings.n_toroidal_transits * settings.n_toroidal_points
    phi = jnp.linspace(0, 2 * jnp.pi * settings.n_toroidal_transits, n_intervals + 1)
    grid = Grid.create_meshgrid([np.sqrt(s), alpha, phi], coordinates="raz")
    nodes, weights = np.polynomial.legendre.leggauss(
        settings.n_bounce_quadrature_points
    )
    quad = jnp.asarray(nodes), jnp.asarray(weights)
    m, n = jnp.asarray(equilibrium.xm), jnp.asarray(equilibrium.xn)
    angles = jnp.linspace(0, 2 * jnp.pi, settings.n_extrema_points, endpoint=False)
    extrema_theta, extrema_phi = jnp.meshgrid(angles, angles / equilibrium.nfp)
    max_wells = settings.max_wells_per_transit * settings.n_toroidal_transits

    @jax.jit
    def kernel(rmnc, zmns, lmns, iotas, edge_flux):
        psi_s = edge_flux / (2 * jnp.pi)

        def position(q: jax.Array) -> jax.Array:
            s, theta, phi = q
            phase = m * theta - n * phi
            r = vmec_radial.interpolate(rmnc, s, half=False) @ jnp.cos(phase)
            z = vmec_radial.interpolate(zmns, s, half=False) @ jnp.sin(phase)
            return jnp.array([r * jnp.cos(phi), r * jnp.sin(phi), z])

        def pest(q):
            s, theta, phi = q
            return theta + vmec_radial.interpolate(lmns, s, half=True) @ jnp.sin(
                m * theta - n * phi
            )

        def iota(s):
            return vmec_radial.interpolate(iotas, s, half=True)

        def magnetic(q):
            # α = θ_PEST - ι φ. Its radial derivative drops out of ∇ψ × ∇α.
            e_s, e_theta, e_phi = jax.jacfwd(position)(q).T
            v_s, v_theta, v_phi = jax.grad(pest)(q)
            transform = iota(q[0])
            t_phi = (transform - v_phi) / v_theta
            tangent = e_phi + t_phi * e_theta
            normal = jnp.cross(e_theta, e_phi)
            jac = e_s @ normal
            b_phi = psi_s * v_theta / jac
            strength = jnp.abs(b_phi) * jnp.linalg.norm(tangent)
            values = jnp.concatenate((jnp.stack((strength, b_phi)), tangent))
            grad_s = normal / jac
            grad_phi = jnp.cross(e_s, e_theta) / jac
            velasco_basis = None
            if not settings.Nemov:
                grad_theta = jnp.cross(e_phi, e_s) / jac
                basis = jnp.stack((grad_s, grad_theta, grad_phi))
                grad_alpha_periodic = (
                    jnp.array((v_s, v_theta, v_phi - transform)) @ basis
                )
                velasco_basis = basis, grad_alpha_periodic
            return values, (
                values,
                grad_s,
                grad_phi,
                e_theta / v_theta,
                jnp.array([1, -v_s / v_theta, 0]),
                jnp.array([0, t_phi, 1]),
                v_theta,
                velasco_basis,
            )

        def sample(s, alpha, phi):
            target = alpha + iota(s) * phi

            coefficients = vmec_radial.interpolate(lmns, s, half=True)
            theta, converged = _invert_pest(target, coefficients, m, n * phi)
            q = jnp.array([s, theta, phi])
            derivative, aux = jax.jacfwd(magnetic, has_aux=True)(q)
            (
                values,
                grad_s,
                grad_phi,
                e_alpha,
                fixed_pest,
                along_line,
                v_theta,
                velasco_basis,
            ) = aux
            valid = converged & (v_theta > 0)
            strength, b_phi = values[:2]
            tangent = values[2:]
            speed = jnp.linalg.norm(tangent)
            along = derivative @ along_line
            unit_b = jnp.sign(b_phi) * tangent / speed
            if not settings.Nemov:
                assert velasco_basis is not None
                basis, grad_alpha_periodic = velasco_basis
                grad_b = derivative[0] @ basis
                grad_b_drift = jnp.cross(unit_b, grad_b) / strength**2
                radial = grad_b_drift @ grad_s
                # ∇α = ∇α_periodic − φ (dι/ds) ∇s, with unwrapped trace φ.
                periodic = grad_b_drift @ grad_alpha_periodic
                secular = -jax.grad(iota)(s) * radial
                return (
                    strength,
                    b_phi,
                    along[0],
                    along[1],
                    radial,
                    periodic,
                    secular,
                    valid,
                )

            d_b_s, d_b_phi_s = (derivative @ fixed_pest)[:2]
            # b × κ removes the tangential acceleration along the field line.
            radial_drift = (
                jnp.sign(b_phi)
                * jnp.cross(tangent, along[2:])
                @ (psi_s * grad_s)
                / speed**3
            )
            correction = (
                jax.grad(iota)(s) * (jnp.cross(psi_s * grad_s, unit_b) @ grad_phi)
                - 2 * d_b_s
                + strength * d_b_phi_s / b_phi
            )
            geometry = jnp.linalg.norm(grad_s) * jnp.linalg.norm(e_alpha)
            return (
                strength,
                b_phi,
                along[0],
                along[1],
                radial_drift,
                d_b_s,
                correction,
                geometry,
                valid,
            )

        def trace(surface):
            *samples, valid = jax.vmap(
                jax.vmap(sample, (None, None, 0)), (None, 0, None)
            )(surface, alpha, phi)
            extrema = jax.vmap(lambda t, p: magnetic(jnp.array([surface, t, p]))[0][0])(
                extrema_theta.ravel(), extrema_phi.ravel()
            )
            lo, hi = _soft_field_extrema(extrema)
            return (*samples, jnp.all(valid), lo, hi)

        strength, b_phi, db_z, db_phi_z, *drift_data, valid, lo, hi = jax.lax.map(
            trace, jnp.asarray(s)
        )
        bounce = Bounce1D(
            grid,
            {
                "|B|": strength,
                "B^zeta": b_phi,
                "|B|_z|r,a": db_z,
                "B^zeta_z|r,a": db_phi_z,
            },
            quad,
            automorphism=(automorphism_sin, grad_automorphism_sin),
            is_reshaped=True,
        )
        pitch_inv, weight = bounce.get_pitch_inv_quad(lo, hi, settings.n_pitch_angles)
        # Request one extra well to detect rather than silently truncate.
        points = cast(
            tuple[jax.Array, jax.Array], bounce.points(pitch_inv, max_wells + 1)
        )
        if settings.Nemov:
            drift, db_s, correction, geometry = drift_data
            time, radial, poloidal = bounce.integrate(
                [_bounce_time, _radial_drift, _poloidal_drift],
                pitch_inv,
                {"radial": drift, "db_s": db_s, "K": correction},
                points=points,
            )
            poloidal *= _soft_well_geometry(bounce._B, geometry, points, pitch_inv, phi)
            poloidal = jnp.where((radial == 0) & (poloidal == 0), 1.0, poloidal)
            angle = jnp.arctan2(jnp.abs(radial), jnp.abs(poloidal))
        else:
            drift, periodic, secular = drift_data
            time, radial, poloidal = bounce.integrate(
                [_bounce_time, _velasco_radial, _velasco_binormal],
                pitch_inv,
                {
                    "radial": drift,
                    "periodic": periodic,
                    "secular": secular,
                    "phi": jnp.broadcast_to(phi, drift.shape),
                },
                points=points,
            )
            # Match DESC's safe drift ratio at a zero denominator.
            angle = jnp.arctan(safediv(radial, poloidal))
        average = jnp.sum(time * angle**2, axis=-1).mean(axis=-2)
        # dℓ / |B| = dφ / |B^φ| on a field line.
        volume_weight = jnp.trapezoid(jnp.abs(1 / b_phi), x=phi, axis=-1).mean(axis=-1)
        result = jnp.sum(average * weight / pitch_inv**2, axis=-1) / (
            2**1.5 * jnp.pi * volume_weight
        )
        overflow = jnp.any(points[1][..., -1] > points[0][..., -1], axis=(1, 2))
        return jnp.where(valid & ~overflow & jnp.isfinite(result), result, jnp.nan)

    def evaluate(wout: vmec_utils.VmecppWOut) -> jax.Array:
        return kernel(wout.rmnc, wout.zmns, wout.lmns, wout.iotas, wout.phi[-1])

    return s, evaluate


def _invert_pest(target, coefficients, m, toroidal_phase):
    """Invert θ + λ with bracketed Newton steps and an implicit derivative."""

    def residual(theta):
        return (theta - target) + coefficients @ jnp.sin(m * theta - toroidal_phase)

    tolerance = 4 * jnp.finfo(target.dtype).eps * jnp.maximum(1, jnp.abs(target))
    # |λ| is bounded by the sum of its Fourier amplitudes.
    radius = jnp.sum(jnp.abs(coefficients)) + tolerance

    def solve(f, start):
        def needs_step(state):
            iteration, _, _, _, value = state
            return (iteration < 64) & (jnp.abs(value) > tolerance)

        def step(state):
            iteration, lo, hi, theta, value = state
            lo = jnp.where(value < 0, theta, lo)
            hi = jnp.where(value > 0, theta, hi)
            slope = jax.grad(f)(theta)
            newton = theta - value / jnp.where(slope > 0, slope, 1)
            use_newton = (slope > 0) & (newton > lo) & (newton < hi)
            theta = jnp.where(use_newton, newton, lo + (hi - lo) / 2)
            return iteration + 1, lo, hi, theta, f(theta)

        return jax.lax.while_loop(
            needs_step, step, (0, start - radius, start + radius, start, f(start))
        )[3]

    def tangent_solve(slope, rhs):
        return rhs / slope(jnp.ones_like(rhs))

    theta = jax.lax.custom_root(residual, target, solve, tangent_solve)
    # Leave room for roundoff when the residual is re-evaluated outside XLA's loop.
    return theta, jnp.abs(residual(theta)) <= 4 * tolerance


def _soft_field_extrema(field):
    # Normalized log-sum-exp bounds each sampled extremum's error by
    # 1e-4 of the mean field and is exact on a constant field.
    mean = field.mean()
    log_count = math.log(field.size)
    temperature = _EXTREMA_RTOL * mean / log_count
    scaled = (field - mean) / temperature
    lo = mean - temperature * (jax.scipy.special.logsumexp(-scaled) - log_count)
    hi = mean + temperature * (jax.scipy.special.logsumexp(scaled) - log_count)
    return lo, hi


def _soft_well_geometry(
    field: jax.Array,
    geometry: jax.Array,
    points: tuple[jax.Array, jax.Array],
    pitch_inv: jax.Array,
    phi: jax.Array,
) -> jax.Array:
    from desc.integrals._interp_utils import interp1d_vec, polyroot_vec

    # Find stationary points of each Hermite segment in its local coordinate.
    local = cast(
        jax.Array,
        polyroot_vec(
            c=field[..., :3] * jnp.array([3, 2, 1]),
            a_min=jnp.array([0.0]),
            a_max=jnp.diff(phi),
            sentinel=-1.0,
        ),
    )
    a, b, c, d = (field[..., i, None] for i in range(4))
    # Keep minima in half-open intervals so knot roots are counted once.
    minima = (
        (0 <= local) & (local < jnp.diff(phi)[:, None]) & (6 * a * local + 2 * b > 0)
    )
    shape = (*field.shape[:-2], -1)
    extrema = (local + phi[:-1, None]).reshape(shape)
    strength = (((a * local + b) * local + c) * local + d).reshape(shape)
    values = interp1d_vec(jnp.maximum(extrema, 0), phi, geometry, method="cubic")
    start, end = points
    x = extrema[..., None, None, :]
    inside = (start[..., None] < x) & (x < end[..., None])
    inside &= minima.reshape(extrema.shape)[..., None, None, :]
    # The Boltzmann-weighted field lies within T log(N) of the minimum.
    # B at the bounce is the field scale for this pitch.
    temperature = _EXTREMA_RTOL * pitch_inv / math.log(extrema.shape[-1])
    logits = -strength[..., None, None, :] / temperature[:, None, :, None, None]
    # Avoid an all -inf softmax for padded wells.
    logits = jnp.where(inside, logits, -jnp.inf)
    has_minimum = jnp.any(inside, axis=-1, keepdims=True)
    logits = jnp.where(has_minimum, logits, 0)
    weights = cast(jax.Array, jax.nn.softmax(logits, axis=-1))
    soft_geometry = cast(
        jax.Array,
        jnp.sum(jnp.where(inside, weights, 0) * values[..., None, None, :], axis=-1),
    )
    # Flat or numerically degenerate wells need not have an isolated minimum.
    midpoint = ((start + end) / 2).reshape(*geometry.shape[:-1], -1)
    fallback = cast(jax.Array, interp1d_vec(midpoint, phi, geometry, method="cubic"))
    fallback = fallback.reshape(start.shape)
    return jnp.where(has_minimum[..., 0], soft_geometry, fallback)


def _parallel_speed(b, pitch):
    # Protect padded/degenerate wells at B == 1/λ; their integration width is zero.
    return jnp.sqrt(jnp.maximum(jnp.abs(1 - pitch * b), 1e-15))


def _bounce_time(_data, b, pitch):
    return 2 / _parallel_speed(b, pitch)


def _radial_drift(data, b, pitch):
    return (1 - 0.5 * pitch * b) * data["radial"] / (b * _parallel_speed(b, pitch))


def _poloidal_drift(data, b, pitch):
    v = _parallel_speed(b, pitch)
    return ((1 - 0.5 * pitch * b) * data["db_s"] / v + v * data["K"]) / b


def _velasco_radial(data, b, pitch):
    return (1 - 0.5 * pitch * b) * data["radial"] / _parallel_speed(b, pitch)


def _velasco_binormal(data, b, pitch):
    drift = data["periodic"] + data["phi"] * data["secular"]
    return (1 - 0.5 * pitch * b) * drift / _parallel_speed(b, pitch)
