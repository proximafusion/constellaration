"""Nemov Γ_c (2008, doi:10.1063/1.2912456) on VMEC flux surfaces.

Uses the public DESC formulation of the Nemov drift ratio in PEST coordinates
and its JAX ``Bounce1D`` quadrature. Derivatives are local to the sampled
complete wells; a well entering or leaving a finite trace can cause a jump.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pydantic

from constellaration.mhd import vmec_utils
from constellaration.mhd.turbulent_transport import _radial_value


class GammaCSettings(pydantic.BaseModel, frozen=True):
    """Low-resolution trace and quadrature for the confinement proxy."""

    n_field_lines: int = pydantic.Field(default=8, ge=1)
    n_toroidal_transits: int = pydantic.Field(default=1, ge=1)
    n_toroidal_points: int = pydantic.Field(default=100, ge=16)
    """Intervals per full toroidal transit, as recommended by DESC Bounce1D."""
    n_pitch_angles: int = pydantic.Field(default=24, ge=2)
    n_bounce_quadrature_points: int = pydantic.Field(default=24, ge=4)
    n_extrema_points: int = pydantic.Field(default=64, ge=16)
    max_wells_per_transit: int = pydantic.Field(default=16, ge=1)


def make_gamma_c(
    equilibrium: vmec_utils.VmecppWOut,
    surfaces: Sequence[float],
    settings: GammaCSettings = GammaCSettings(),
) -> tuple[np.ndarray, Callable[[vmec_utils.VmecppWOut], jax.Array]]:
    """Prepare a float64 JIT/grad-ready VMEC wout → Nemov Γ_c profile.

    Returns ``(s, evaluate)`` where ``s`` is normalized toroidal flux. Use
    interior surfaces and pass wouts with the same mode layout and radial grid.
    VMEC's geometry, stream function and iota are interpolated on their native
    radial grids. The field is reconstructed as ∇ψ × ∇α, with ψ = Φ/(2π).
    """
    from desc.grid import Grid
    from desc.integrals.bounce_integral import Bounce1D
    from desc.integrals.quad_utils import automorphism_sin, grad_automorphism_sin

    if equilibrium.lasym:
        raise NotImplementedError("Nemov Gamma_c requires stellarator symmetry")
    if equilibrium.ns < 5:
        raise ValueError("Nemov Gamma_c needs at least five VMEC radial points")
    s = np.asarray(surfaces, dtype=float)
    if s.ndim != 1 or not s.size or not np.all((0 < s) & (s < 1)):
        raise ValueError("Nemov Gamma_c needs nonempty surface labels in (0, 1)")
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

        def position(q):
            s, theta, phi = q
            phase = m * theta - n * phi
            r = _radial_value(rmnc, s, half=False) @ jnp.cos(phase)
            z = _radial_value(zmns, s, half=False) @ jnp.sin(phase)
            return jnp.array([r * jnp.cos(phi), r * jnp.sin(phi), z])

        def pest(q):
            s, theta, phi = q
            return theta + _radial_value(lmns, s, half=True) @ jnp.sin(
                m * theta - n * phi
            )

        def iota(s):
            return _radial_value(iotas, s, half=True)

        def magnetic(q):
            # α = θ_PEST - ι φ. Its radial derivative drops out of ∇ψ × ∇α.
            e_s, e_theta, e_phi = jax.jacfwd(position)(q).T
            v_s, v_theta, v_phi = jax.grad(pest)(q)
            t_phi = (iota(q[0]) - v_phi) / v_theta
            tangent = e_phi + t_phi * e_theta
            normal = jnp.cross(e_theta, e_phi)
            jac = e_s @ normal
            b_phi = psi_s * v_theta / jac
            strength = jnp.abs(b_phi) * jnp.linalg.norm(tangent)
            values = jnp.concatenate((jnp.stack((strength, b_phi)), tangent))
            return values, (
                values,
                normal / jac,
                jnp.cross(e_s, e_theta) / jac,
                e_theta / v_theta,
                jnp.array([1, -v_s / v_theta, 0]),
                jnp.array([0, t_phi, 1]),
            )

        def sample(s, alpha, phi):
            target = alpha + iota(s) * phi

            def step(_, theta):
                q = jnp.array([s, theta, phi])
                return theta - (pest(q) - target) / jax.grad(pest)(q)[1]

            theta = jax.lax.fori_loop(0, 8, step, target)
            q = jnp.array([s, theta, phi])
            derivative, aux = jax.jacfwd(magnetic, has_aux=True)(q)
            values, grad_s, grad_phi, e_alpha, fixed_pest, along_line = aux
            strength, b_phi = values[:2]
            tangent = values[2:]
            speed = jnp.linalg.norm(tangent)
            along = derivative @ along_line
            d_b_s, d_b_phi_s = (derivative @ fixed_pest)[:2]
            unit_b = jnp.sign(b_phi) * tangent / speed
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
            )

        def trace(surface):
            (
                strength,
                b_phi,
                db_z,
                db_phi_z,
                drift,
                db_s,
                correction,
                geometry,
            ) = jax.vmap(jax.vmap(sample, (None, None, 0)), (None, 0, None))(
                surface, alpha, phi
            )
            extrema = jax.vmap(lambda t, p: magnetic(jnp.array([surface, t, p]))[0][0])(
                extrema_theta.ravel(), extrema_phi.ravel()
            )
            return (
                strength,
                b_phi,
                db_z,
                db_phi_z,
                drift,
                db_s,
                correction,
                geometry,
                extrema.min(),
                extrema.max(),
            )

        (
            strength,
            b_phi,
            db_z,
            db_phi_z,
            drift,
            db_s,
            correction,
            geometry,
            lo,
            hi,
        ) = jax.lax.map(trace, jnp.asarray(s))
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
        left, right = bounce.points(pitch_inv, max_wells + 1)
        points = jnp.asarray(left), jnp.asarray(right)
        time, radial, poloidal = bounce.integrate(
            [_bounce_time, _radial_drift, _poloidal_drift],
            pitch_inv,
            {"radial": drift, "db_s": db_s, "K": correction},
            points=points,
        )
        poloidal *= bounce.interp_to_argmin(geometry, points)
        poloidal = jnp.where((radial == 0) & (poloidal == 0), 1.0, poloidal)
        angle = jnp.arctan2(jnp.abs(radial), jnp.abs(poloidal))
        average = jnp.sum(time * angle**2, axis=-1).mean(axis=-2)
        length = jnp.trapezoid(jnp.abs(1 / b_phi), x=phi, axis=-1).mean(axis=-1)
        result = jnp.sum(average * weight / pitch_inv**2, axis=-1) / (
            2**1.5 * jnp.pi * length
        )
        overflow = jnp.any(points[1][..., -1] > points[0][..., -1], axis=(1, 2))
        return jnp.asarray(jnp.where(overflow, jnp.nan, result))

    def evaluate(wout: vmec_utils.VmecppWOut):
        return kernel(wout.rmnc, wout.zmns, wout.lmns, wout.iotas, wout.phi[-1])

    return s, evaluate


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
