from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import vmec_utils

# Ellipse perimeter at fixed area is strictly increasing in log(a/b) >= 0.
# The table is computed once, independently of any equilibrium. Interpolating
# its inverse avoids differentiating a numerical root finder near circularity.
_LOG_ELONGATION = np.linspace(0, np.log(200), 16385)
_ANGLE = 2 * np.pi * np.arange(128) / 128
_PERIMETER_RATIO = np.sqrt(
    np.exp(_LOG_ELONGATION[:, None]) * np.sin(_ANGLE) ** 2
    + np.exp(-_LOG_ELONGATION[:, None]) * np.cos(_ANGLE) ** 2
).mean(axis=1)


def max_elongation(
    equilibrium: vmec_utils.VmecppWOut,
    n_poloidal_points: int,
    n_toroidal_points: int,
) -> jax.Array:
    """Maximum perimeter/area ellipse elongation over sampled axis-normal sections.

    Unlike the legacy polygon, periodic quadrature integrates the perimeter
    and area from the tangent of each section, avoiding a zero-length edge.
    """
    if equilibrium.lasym:
        raise NotImplementedError("Non-stellarator symmetric equilibria not supported.")
    xm, xn = equilibrium.xm, equilibrium.xn
    nfp = equilibrium.nfp
    n_theta = max(64, n_poloidal_points)
    theta = 2 * jnp.pi * jnp.arange(n_theta) / n_theta
    phi_grid = jnp.linspace(0, 2 * jnp.pi / nfp, n_toroidal_points)
    r_edge, z_edge = equilibrium.rmnc[:, -1], equilibrium.zmns[:, -1]
    r_axis, z_axis = equilibrium.raxis_cc, equilibrium.zaxis_cs
    n_axis = xn[: r_axis.size]

    def cylindrical(r, z, dr, dz, phi):
        c, s = jnp.cos(phi), jnp.sin(phi)
        return jnp.stack([r * c, r * s, z]), jnp.stack(
            [dr * c - r * s, dr * s + r * c, dz]
        )

    def edge(t, p):
        # Match the reporting model's handedness convention for this metric.
        phase = xm * t + xn * p
        c, s = jnp.cos(phase), jnp.sin(phase)
        return cylindrical(
            r_edge @ c, z_edge @ s, -(r_edge * xn) @ s, (z_edge * xn) @ c, p
        )

    def section(phi):
        c, s = jnp.cos(n_axis * phi), jnp.sin(n_axis * phi)
        origin, axis_tangent = cylindrical(
            r_axis @ c, z_axis @ s, -(r_axis * n_axis) @ s, (z_axis * n_axis) @ c, phi
        )
        direction = axis_tangent / jnp.linalg.norm(axis_tangent)
        tolerance = jnp.maximum(
            1e-12, 32 * jnp.finfo(origin.dtype).eps * jnp.linalg.norm(origin)
        )

        def sample(t):
            def intersection(p):
                position, dp = edge(t, p)
                return (position - origin) @ direction, dp @ direction

            p = _newton_root(intersection, phi, tolerance)
            position, dp = edge(t, p)
            phase = xm * t + xn * p
            rt = -(r_edge * xm) @ jnp.sin(phase)
            zt = (z_edge * xm) @ jnp.cos(phase)
            dt = jnp.array([rt * jnp.cos(p), rt * jnp.sin(p), zt])
            tangent = dt - dp * (dt @ direction) / (dp @ direction)
            return position - origin, tangent

        pos, tangent = jax.vmap(sample)(theta)
        perimeter = 2 * jnp.pi * jnp.mean(jnp.linalg.norm(tangent, axis=1))
        area = jnp.pi * jnp.abs(jnp.mean(jnp.cross(pos, tangent) @ direction))
        ratio = perimeter / jnp.sqrt(4 * jnp.pi * area)
        elongation = jnp.exp(jnp.interp(ratio, _PERIMETER_RATIO, _LOG_ELONGATION))
        return jnp.where(ratio <= _PERIMETER_RATIO[-1], elongation, jnp.nan)

    return jnp.max(jax.vmap(section)(phi_grid))


def average_triangularity(
    surface: surface_rz_fourier.SurfaceRZFourier,
    n_poloidal_points: int = 201,
) -> jax.Array:
    """Average triangularity of the two stellarator symmetry sections."""
    if not surface.is_stellarator_symmetric:
        raise NotImplementedError("Non-stellarator symmetric surfaces not supported.")
    return _triangularity(
        surface.r_cos.ravel(),
        surface.z_sin.ravel(),
        surface.poloidal_modes.ravel(),
        surface.toroidal_modes.ravel() * surface.n_field_periods,
        surface.n_field_periods,
        n_poloidal_points,
    )


def equilibrium_average_triangularity(equilibrium: vmec_utils.VmecppWOut) -> jax.Array:
    """Average triangularity of the equilibrium's outermost flux surface."""
    if equilibrium.lasym:
        raise NotImplementedError("Non-stellarator symmetric surfaces not supported.")
    return _triangularity(
        equilibrium.rmnc[:, -1],
        equilibrium.zmns[:, -1],
        equilibrium.xm,
        equilibrium.xn,
        equilibrium.nfp,
        201,
    )


def _newton_root(
    evaluate: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    start: jax.Array,
    tolerance: jax.Array,
) -> jax.Array:
    """Solve a scalar equation given its residual and derivative."""

    def refine(_, t: jax.Array) -> jax.Array:
        def needs_step(state):
            iteration, _, (residual, _) = state
            return (iteration < 32) & (jnp.abs(residual) > tolerance)

        def step(state):
            iteration, angle, (residual, derivative) = state
            angle = angle - residual / derivative
            return iteration + 1, angle, evaluate(angle)

        return jax.lax.while_loop(needs_step, step, (0, t, evaluate(t)))[1]

    def solve_tangent(
        linearized_slope: Callable[[jax.Array], jax.Array], rhs: jax.Array
    ) -> jax.Array:
        return rhs / linearized_slope(jnp.ones_like(rhs))

    angle = jax.lax.custom_root(lambda t: evaluate(t)[0], start, refine, solve_tangent)
    return jax.lax.select(
        jnp.abs(evaluate(angle)[0]) <= tolerance, angle, jnp.full_like(angle, jnp.nan)
    )


def _triangularity(r_cos, z_sin, m, n, nfp, n_theta):
    # The grid only seeds the extrema searches; don't sample the seam twice.
    theta = jnp.linspace(0, 2 * jnp.pi, n_theta, endpoint=False)
    eps = 16 * jnp.finfo(theta.dtype).eps

    def one_plane(phi: float) -> jax.Array:
        def phase(t):
            return t[..., None] * m - phi * n

        def radius(t):
            return jnp.cos(phase(t)) @ r_cos

        r = radius(theta)
        z = jnp.sin(phase(theta)) @ z_sin

        def height_slope(t):
            p = phase(t)
            return jnp.cos(p) @ (m * z_sin), -jnp.sin(p) @ (m**2 * z_sin)

        top = _newton_root(
            height_slope, theta[jnp.argmax(z)], eps * jnp.sum(jnp.abs(m * z_sin))
        )

        def radius_slope(t):
            p = phase(t)
            return -jnp.sin(p) @ (m * r_cos), -jnp.cos(p) @ (m**2 * r_cos)

        def radial_extremum(index):
            t = _newton_root(
                radius_slope, theta[index], eps * jnp.sum(jnp.abs(m * r_cos))
            )
            return radius(t)

        # Preserve the legacy poloidal mean, exactly (the m=0 modes). It
        # does not depend on the angle origin, but is not an area centroid.
        mean_radius = jnp.sum((m == 0) * r_cos * jnp.cos(phi * n))
        width = radial_extremum(jnp.argmax(r)) - radial_extremum(jnp.argmin(r))
        return 2 * (mean_radius - radius(top)) / width

    # At each stellarator symmetry plane top and bottom have the same radius.
    return (one_plane(0.0) + one_plane(jnp.pi / nfp)) / 2
