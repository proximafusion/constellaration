from collections.abc import Callable
from functools import partial
from typing import NamedTuple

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


class _Edge(NamedTuple):
    """The boundary and magnetic axis of an equilibrium, for its cross-sections."""

    xm: jax.Array
    xn: jax.Array
    r_edge: jax.Array
    z_edge: jax.Array
    r_axis: jax.Array
    z_axis: jax.Array
    n_axis: jax.Array
    theta: jax.Array
    period: jax.Array


def max_elongation(
    equilibrium: vmec_utils.VmecppWOut,
    n_poloidal_points: int,
    n_toroidal_points: int,
) -> jax.Array:
    """Refine the best sampled axis-normal ellipse elongation over one period.

    Use at least 64 poloidal points. The toroidal grid seeds a continuous search.
    """
    if equilibrium.lasym:
        raise NotImplementedError("Non-stellarator symmetric equilibria not supported.")
    return _max_elongation(
        equilibrium.xm,
        equilibrium.xn,
        equilibrium.rmnc[:, -1],
        equilibrium.zmns[:, -1],
        equilibrium.raxis_cc,
        equilibrium.zaxis_cs,
        nfp=int(equilibrium.nfp),
        n_theta=max(64, n_poloidal_points),
        n_toroidal_points=n_toroidal_points,
    )


@partial(jax.jit, static_argnames=("nfp", "n_theta", "n_toroidal_points"))
def _max_elongation(
    xm: jax.Array,
    xn: jax.Array,
    r_edge: jax.Array,
    z_edge: jax.Array,
    r_axis: jax.Array,
    z_axis: jax.Array,
    *,
    nfp: int,
    n_theta: int,
    n_toroidal_points: int,
) -> jax.Array:
    period = 2 * jnp.pi / nfp
    edge = _Edge(
        xm=jnp.asarray(xm),
        xn=jnp.asarray(xn),
        r_edge=r_edge,
        z_edge=z_edge,
        r_axis=r_axis,
        z_axis=z_axis,
        n_axis=jnp.asarray(xn)[: r_axis.size],
        theta=2 * jnp.pi * jnp.arange(n_theta) / n_theta,
        period=jnp.asarray(period),
    )
    phi_grid = jnp.linspace(0, period, n_toroidal_points, endpoint=False)
    # The ratio increases monotonically with elongation. Refine it before
    # applying the interpolated inverse, using the sampled peak as a fallback.
    sampled = jax.lax.stop_gradient(
        jax.vmap(_section_ratio, in_axes=(0, None))(phi_grid, edge)
    )
    best = jnp.argmax(sampled)
    center = phi_grid[best]
    spacing = period / n_toroidal_points
    peak = _golden_section_maximum(center - spacing, center + spacing, edge)
    peak = jax.lax.stop_gradient(peak)
    refined = _section_ratio(peak, edge)
    angle = jnp.where(refined > sampled[best], peak, center)
    # Envelope derivative at an isolated peak: only the section depends on the design.
    ratio = _section_ratio(jax.lax.stop_gradient(angle), edge)
    elongation = jnp.exp(jnp.interp(ratio, _PERIMETER_RATIO, _LOG_ELONGATION))
    valid = jnp.all(jnp.isfinite(sampled)) & jnp.isfinite(refined)
    return jnp.where(valid & (ratio <= _PERIMETER_RATIO[-1]), elongation, jnp.nan)


def _cylindrical(r, z, dr, dz, phi):
    c, s = jnp.cos(phi), jnp.sin(phi)
    return jnp.stack([r * c, r * s, z]), jnp.stack([dr * c - r * s, dr * s + r * c, dz])


def _edge_point(t: jax.Array, p: jax.Array, edge: _Edge):
    """The boundary point at poloidal angle `t`, toroidal angle `p`, and d/dp."""
    # Match the reporting model's handedness convention for this metric.
    phase = edge.xm * t + edge.xn * p
    c, s = jnp.cos(phase), jnp.sin(phase)
    return _cylindrical(
        edge.r_edge @ c,
        edge.z_edge @ s,
        -(edge.r_edge * edge.xn) @ s,
        (edge.z_edge * edge.xn) @ c,
        p,
    )


def _plane_intersection(
    p: jax.Array,
    t: jax.Array,
    origin: jax.Array,
    direction: jax.Array,
    edge: _Edge,
) -> tuple[jax.Array, jax.Array]:
    """Signed distance of the boundary point from the plane, and its d/dp."""
    position, dp = _edge_point(t, p, edge)
    return (position - origin) @ direction, dp @ direction


def _section_point(
    t: jax.Array,
    phi: jax.Array,
    origin: jax.Array,
    direction: jax.Array,
    tolerance: jax.Array,
    edge: _Edge,
) -> tuple[jax.Array, jax.Array]:
    """Where the boundary at poloidal angle `t` crosses the plane, and its tangent."""
    p = _newton_root(_plane_intersection, phi, tolerance, (t, origin, direction, edge))
    position, dp = _edge_point(t, p, edge)
    phase = edge.xm * t + edge.xn * p
    rt = -(edge.r_edge * edge.xm) @ jnp.sin(phase)
    zt = (edge.z_edge * edge.xm) @ jnp.cos(phase)
    dt = jnp.array([rt * jnp.cos(p), rt * jnp.sin(p), zt])
    tangent = dt - dp * (dt @ direction) / (dp @ direction)
    return position - origin, tangent


def _section_ratio(phi: jax.Array, edge: _Edge) -> jax.Array:
    """Perimeter over the circle of equal area, in the plane normal to the axis."""
    phi = phi % edge.period
    c, s = jnp.cos(edge.n_axis * phi), jnp.sin(edge.n_axis * phi)
    origin, axis_tangent = _cylindrical(
        edge.r_axis @ c,
        edge.z_axis @ s,
        -(edge.r_axis * edge.n_axis) @ s,
        (edge.z_axis * edge.n_axis) @ c,
        phi,
    )
    direction = axis_tangent / jnp.linalg.norm(axis_tangent)
    tolerance = jnp.maximum(
        1e-12, 32 * jnp.finfo(origin.dtype).eps * jnp.linalg.norm(origin)
    )
    pos, tangent = jax.vmap(_section_point, in_axes=(0, None, None, None, None, None))(
        edge.theta, phi, origin, direction, tolerance, edge
    )
    perimeter = 2 * jnp.pi * jnp.mean(jnp.linalg.norm(tangent, axis=1))
    area = jnp.pi * jnp.abs(jnp.mean(jnp.cross(pos, tangent) @ direction))
    return perimeter / jnp.sqrt(4 * jnp.pi * area)


_GOLDEN_FRACTION = (np.sqrt(5) - 1) / 2

# lo, hi, x, y, f(x), f(y), and the cross-sections searched.
_GoldenState = tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, _Edge
]


def _golden_section_maximum(lo: jax.Array, hi: jax.Array, edge: _Edge) -> jax.Array:
    """Locate a local peak of the section ratio in a bracket.

    Reuses one evaluation per step.
    """
    x = hi - _GOLDEN_FRACTION * (hi - lo)
    y = lo + _GOLDEN_FRACTION * (hi - lo)
    initial = (lo, hi, x, y, _section_ratio(x, edge), _section_ratio(y, edge), edge)
    lo, hi, _, _, fx, fy, _ = jax.lax.while_loop(
        _golden_searching, _golden_step, initial
    )
    return jax.lax.select(
        jnp.isfinite(fx) & jnp.isfinite(fy), (lo + hi) / 2, jnp.full_like(lo, jnp.nan)
    )


def _golden_searching(state: _GoldenState) -> jax.Array:
    lo, hi, _, _, fx, fy, _ = state
    tolerance = max(1e-6, 32 * float(jnp.finfo(lo.dtype).eps))
    return (hi - lo > tolerance) & jnp.isfinite(fx) & jnp.isfinite(fy)


def _golden_step(state: _GoldenState) -> _GoldenState:
    _, _, _, _, fx, fy, _ = state
    return jax.lax.cond(fx >= fy, _golden_keep_left, _golden_keep_right, state)


def _golden_keep_left(state: _GoldenState) -> _GoldenState:
    lo, _, x, y, fx, _, edge = state
    new = y - _GOLDEN_FRACTION * (y - lo)
    return lo, y, new, x, _section_ratio(new, edge), fx, edge


def _golden_keep_right(state: _GoldenState) -> _GoldenState:
    _, hi, x, y, _, fy, edge = state
    new = x + _GOLDEN_FRACTION * (hi - x)
    return x, hi, y, new, fy, _section_ratio(new, edge), edge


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
        nfp=int(surface.n_field_periods),
        n_theta=n_poloidal_points,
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
        nfp=int(equilibrium.nfp),
        n_theta=201,
    )


# A scalar residual and its derivative with respect to the unknown, at
# `residual(unknown, *args)`. It must be a module-level function: it is
# hashed as a static argument.
Residual = Callable[..., tuple[jax.Array, jax.Array]]


def _newton_root(
    residual: Residual, start: jax.Array, tolerance: jax.Array, args: tuple
) -> jax.Array:
    """Solve `residual(t, *args)[0] == 0` from `start`; NaN if it doesn't converge."""
    angle = _newton_iterate(residual, start, tolerance, args)
    converged = jnp.abs(residual(angle, *args)[0]) <= tolerance
    return jax.lax.select(converged, angle, jnp.full_like(angle, jnp.nan))


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _newton_iterate(
    residual: Residual, start: jax.Array, tolerance: jax.Array, args: tuple
) -> jax.Array:
    initial = (0, start, residual(start, *args), tolerance, args)
    return jax.lax.while_loop(
        _newton_continues,
        partial(_newton_step, residual),
        initial,
    )[1]


def _newton_continues(state) -> jax.Array:
    iteration, _, (value, _), tolerance, _ = state
    return (iteration < 32) & (jnp.abs(value) > tolerance)


def _newton_step(residual: Residual, state):
    iteration, angle, (value, derivative), tolerance, args = state
    angle = angle - value / derivative
    return iteration + 1, angle, residual(angle, *args), tolerance, args


def _residual_value(residual: Residual, t: jax.Array, args: tuple) -> jax.Array:
    return residual(t, *args)[0]


@_newton_iterate.defjvp
def _newton_iterate_jvp(residual: Residual, primals, tangents):
    # Implicit function theorem: the root moves so the residual stays zero.
    # It does not depend on the starting point or the tolerance.
    start, tolerance, args = primals
    args_dot = tangents[2]
    root = _newton_iterate(residual, start, tolerance, args)
    _, slope = jax.jvp(
        partial(_residual_value, residual, args=args),
        (root,),
        (jnp.ones_like(root),),
    )
    _, shift = jax.jvp(partial(_residual_value, residual, root), (args,), (args_dot,))
    return root, -shift / slope


@partial(jax.jit, static_argnames=("nfp", "n_theta"))
def _triangularity(r_cos, z_sin, m, n, nfp: int, n_theta: int):
    # The grid only seeds the extrema searches; don't sample the seam twice.
    theta = jnp.linspace(0, 2 * jnp.pi, n_theta, endpoint=False)
    m, n = jnp.asarray(m), jnp.asarray(n)
    # At each stellarator symmetry plane top and bottom have the same radius.
    return (
        _plane_triangularity(jnp.asarray(0.0), r_cos, z_sin, m, n, theta)
        + _plane_triangularity(jnp.asarray(jnp.pi / nfp), r_cos, z_sin, m, n, theta)
    ) / 2


def _poloidal_phase(t, phi, m, n):
    return t[..., None] * m - phi * n


def _plane_radius(t, phi, m, n, r_cos):
    return jnp.cos(_poloidal_phase(t, phi, m, n)) @ r_cos


def _height_slope(t, phi, m, n, z_sin):
    """dZ/dtheta and its derivative: zero at the height extrema."""
    p = _poloidal_phase(t, phi, m, n)
    return jnp.cos(p) @ (m * z_sin), -jnp.sin(p) @ (m**2 * z_sin)


def _radius_slope(t, phi, m, n, r_cos):
    """dR/dtheta and its derivative: zero at the radial extrema."""
    p = _poloidal_phase(t, phi, m, n)
    return -jnp.sin(p) @ (m * r_cos), -jnp.cos(p) @ (m**2 * r_cos)


def _plane_triangularity(phi, r_cos, z_sin, m, n, theta) -> jax.Array:
    eps = 16 * jnp.finfo(theta.dtype).eps
    r = _plane_radius(theta, phi, m, n, r_cos)
    z = jnp.sin(_poloidal_phase(theta, phi, m, n)) @ z_sin
    top = _newton_root(
        _height_slope,
        theta[jnp.argmax(z)],
        eps * jnp.sum(jnp.abs(m * z_sin)),
        (phi, m, n, z_sin),
    )
    radial_tolerance = eps * jnp.sum(jnp.abs(m * r_cos))
    radial_args = (phi, m, n, r_cos)
    outer = _newton_root(
        _radius_slope, theta[jnp.argmax(r)], radial_tolerance, radial_args
    )
    inner = _newton_root(
        _radius_slope, theta[jnp.argmin(r)], radial_tolerance, radial_args
    )
    # Preserve the legacy poloidal mean, exactly (the m=0 modes). It
    # does not depend on the angle origin, but is not an area centroid.
    mean_radius = jnp.sum((m == 0) * r_cos * jnp.cos(phi * n))
    width = _plane_radius(outer, phi, m, n, r_cos) - _plane_radius(
        inner, phi, m, n, r_cos
    )
    return 2 * (mean_radius - _plane_radius(top, phi, m, n, r_cos)) / width
