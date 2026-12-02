"""Differentiable Nemov Γ_c (doi:10.1063/1.2912456, Eq. 61).

Boozer-coordinate adaptation of DESC's ``Gamma_c`` (not ``Gamma_c Velasco``).
Bounce integrals use complete wells on finite traces, so derivatives are local
to a fixed well topology and can jump when wells enter or leave a trace.
"""

from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pydantic

from constellaration.boozer import boozer
from constellaration.mhd import vmec_utils


class GammaCSettings(pydantic.BaseModel, frozen=True):
    """Finite trace and quadrature resolution (defaults are the low-fidelity preset)."""

    n_field_lines: int = pydantic.Field(default=32, ge=1)
    n_toroidal_transits: int = pydantic.Field(default=1, ge=1)
    n_toroidal_points: int = pydantic.Field(default=128, ge=16)
    """Bounce search intervals per full toroidal transit."""
    n_pitch_angles: int = pydantic.Field(default=32, ge=2)
    n_bounce_quadrature_points: int = pydantic.Field(default=32, ge=4)
    n_extrema_points: int = pydantic.Field(default=96, ge=16)
    """Samples per angle on one field period when estimating the pitch range."""


class _Fourier(NamedTuple):
    # Columns: |B|, R, Z, ν (cylindrical φ = ζ - ν).
    cos: jax.Array
    sin: jax.Array


def make_gamma_c(
    equilibrium: vmec_utils.VmecppWOut,
    surfaces: Sequence[float],
    settings: GammaCSettings = GammaCSettings(),
) -> tuple[np.ndarray, Callable[[vmec_utils.VmecppWOut], jax.Array]]:
    """Prepare a JIT/grad-ready wout → Nemov profile at native VMEC half-grid s.

    Returns ``(actual_s, evaluate)``. Requests snap to the nearest half-grid
    surface, in input order. Adjacent half-grid surfaces provide the radial
    derivatives at fixed Boozer angles; axis and edge use one-sided stencils.
    Run in float64; the callable takes a wout with the same fixed resolution.
    """
    ns = equilibrium.ns
    if ns < 4:
        raise ValueError("Gamma_c needs at least three VMEC half-grid surfaces")
    requested = np.asarray(surfaces)
    if (
        requested.ndim != 1
        or not requested.size
        or not np.all((requested >= 0) & (requested <= 1))
    ):
        raise ValueError("Gamma_c requires nonempty surface labels in [0, 1]")
    half = (np.arange(ns - 1) + 0.5) / (ns - 1)
    targets = np.abs(half - requested[:, None]).argmin(axis=1)
    centers = targets.clip(1, ns - 3)
    stencils = centers[:, None] + np.arange(-1, 2)
    selected = np.unique(stencils)
    indices = jnp.asarray(np.searchsorted(selected, targets))
    neighbors = jnp.asarray(np.searchsorted(selected, stencils))
    # Derivative weights of the quadratic interpolant, including at the endpoints.
    offset = targets - centers
    weights = (ns - 1) * jnp.asarray(
        np.stack((offset - 0.5, -2 * offset, offset + 0.5), axis=-1)
    )
    mboz, nboz = max(6 * equilibrium.mpol, 2), max(2 * equilibrium.ntor - 1, 0)
    transform = boozer.make_transform(
        {key: getattr(equilibrium, key) for key in ("xm", "xn", "xm_nyq", "xn_nyq")},
        nfp=equilibrium.nfp,
        ns=ns,
        mboz=mboz,
        nboz=nboz,
        surfaces=half[selected],
        asym=equilibrium.lasym,
    )
    keys = ["iotas", "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc"]
    asym = equilibrium.lasym
    if asym:
        keys += ["rmns", "zmnc", "lmnc", "bmns", "bsubumns", "bsubvmns"]
    nfp = equilibrium.nfp

    @jax.jit
    def evaluate_fields(fields, toroidal_flux):
        spectrum, out = transform(fields)

        def coeff(key, asymmetric=False):
            return out[key] if asym or not asymmetric else jnp.zeros_like(out["bmnc_b"])

        cos = jnp.stack(
            (
                coeff("bmnc_b"),
                coeff("rmnc_b"),
                coeff("zmnc_b", True),
                coeff("numnc_b", True),
            ),
            axis=-1,
        )
        sin = jnp.stack(
            (
                coeff("bmns_b", True),
                coeff("rmns_b", True),
                coeff("zmns_b"),
                coeff("numns_b"),
            ),
            axis=-1,
        )
        iota, current = spectrum.iota, out["buco_b"]
        g_plus_i = out["bvco_b"] + iota * current

        def derivative(x):
            return jnp.einsum("sk,sk...->s...", weights, x[neighbors])

        return _profile(
            spectrum.xm_b,
            spectrum.xn_b,
            nfp,
            mboz,
            nboz,
            settings,
            _Fourier(cos[indices], sin[indices]),
            _Fourier(derivative(cos), derivative(sin)),
            iota[indices],
            derivative(iota),
            current[indices],
            g_plus_i[indices],
            derivative(g_plus_i),
            toroidal_flux / (2 * jnp.pi),
        )

    def evaluate(wout: vmec_utils.VmecppWOut):
        return evaluate_fields({key: getattr(wout, key) for key in keys}, wout.phi[-1])

    return half[targets], evaluate


@partial(jax.jit, static_argnames=("nfp", "mpol", "ntor", "settings"))
def _profile(
    m,
    n,
    nfp,
    mpol,
    ntor,
    settings,
    field,
    radial,
    iota,
    iota_s,
    current,
    flux_fn,
    flux_fn_s,
    psi_s,
):
    quad = tuple(
        map(
            jnp.asarray,
            np.polynomial.legendre.leggauss(settings.n_bounce_quadrature_points),
        )
    )
    labels = jnp.linspace(0, 2 * jnp.pi, settings.n_field_lines, endpoint=False)
    return jax.lax.map(
        lambda data: _surface(
            m, n, nfp, mpol, ntor, settings, quad, labels, *data, psi_s
        ),
        (field, radial, iota, iota_s, current, flux_fn, flux_fn_s),
    )


def _surface(
    m,
    n,
    nfp,
    mpol,
    ntor,
    settings,
    quad,
    labels,
    field,
    radial,
    iota,
    iota_s,
    current,
    flux_fn,
    flux_fn_s,
    psi_s,
):
    # Uniform open pitch quadrature in p = 1/λ; dλ = dp / p².
    angle = jnp.linspace(0, 2 * jnp.pi, settings.n_extrema_points, endpoint=False)
    cm, sm = jnp.cos(angle[:, None] * m), jnp.sin(angle[:, None] * m)
    cn, sn = jnp.cos(angle[:, None] * n / nfp), jnp.sin(angle[:, None] * n / nfp)
    b, bs = field.cos[:, 0], field.sin[:, 0]
    grid = cm @ (cn * b - sn * bs).T + sm @ (sn * b + cn * bs).T
    dp = (grid.max() - grid.min()) / settings.n_pitch_angles
    pitches = grid.min() + dp * (jnp.arange(settings.n_pitch_angles) + 0.5)

    frequency = m * iota - n
    # Pack Fourier derivatives for separable evaluation on the field-line grid.
    derivatives = jnp.stack((frequency, m), axis=-1)[..., None]
    projection = []
    for coeff, other, dr, dr_other in (
        (field.cos, field.sin, radial.cos, radial.sin),
        (field.sin, -field.cos, radial.sin, -radial.cos),
    ):
        packed = jnp.concatenate(
            (
                coeff,
                dr,
                (derivatives * other[:, None, :]).reshape(m.size, 8),
                -(frequency[:, None] ** 2) * coeff[:, 1:],
                jnp.stack(
                    (-m * frequency * coeff[:, 3], frequency * dr_other[:, 3]), axis=-1
                ),
            ),
            axis=-1,
        )
        projection.append(
            jnp.zeros((2 * ntor + 1, mpol, packed.shape[-1]))
            .at[n // nfp + ntor, m]
            .set(packed)
        )
    cos, sin = projection
    toroidal_modes = nfp * jnp.arange(-ntor, ntor + 1)

    def trace(alpha):
        ends = jnp.array([0, 2 * jnp.pi * settings.n_toroidal_transits])

        def step(_, z):
            phase = alpha * m + z[:, None] * frequency
            c, s = jnp.cos(phase), jnp.sin(phase)
            nu = c @ field.cos[:, 3] + s @ field.sin[:, 3]
            nu_z = c @ (frequency * field.sin[:, 3]) - s @ (frequency * field.cos[:, 3])
            return z - (z - nu - ends) / (1 - nu_z)

        start, stop = jax.lax.fori_loop(0, 10, step, ends)
        zeta = jnp.linspace(
            start, stop, 1 + settings.n_toroidal_points * settings.n_toroidal_transits
        )
        theta = (alpha + iota * zeta)[:, None] * jnp.arange(mpol)
        z = -zeta[:, None] * toroidal_modes
        c, s = jnp.cos(z), jnp.sin(z)
        mixed_cos = jnp.einsum("zn,nmk->zmk", c, cos) + jnp.einsum(
            "zn,nmk->zmk", s, sin
        )
        mixed_sin = jnp.einsum("zn,nmk->zmk", c, sin) - jnp.einsum(
            "zn,nmk->zmk", s, cos
        )
        data = (
            jnp.cos(theta)[..., None] * mixed_cos
            + jnp.sin(theta)[..., None] * mixed_sin
        ).sum(axis=1)
        return zeta, _nemov_integrands(data, iota_s, current, flux_fn, flux_fn_s, psi_s)

    zeta, (samples, b_line) = jax.vmap(trace)(labels)
    length = jnp.trapezoid(samples[..., 0] ** -2, x=zeta, axis=-1).mean()
    dz = zeta[:, 1] - zeta[:, 0]
    # Hermite coefficients per unit cell: exact |B| slopes, centered slopes for
    # the remaining channels.
    slope = jnp.gradient(samples, axis=1).at[..., 0].set(b_line * dz[:, None])
    y0, y1 = samples[:, :-1], samples[:, 1:]
    d0, d1 = slope[:, :-1], slope[:, 1:]
    cubic = jnp.stack(
        (y0, d0, 3 * (y1 - y0) - 2 * d0 - d1, 2 * (y0 - y1) + d0 + d1), axis=-2
    )
    minima, minimum_x = _cell_minima(cubic[..., 0])
    # Exact upper bound from monotone runs of the sampled field: each run has
    # at most one crossing per pitch. Use a larger static buffer when needed.
    ascending = jnp.diff(samples[..., 0], axis=-1) > 0
    runs = 1 + jnp.sum(ascending[:, 1:] != ascending[:, :-1], axis=-1)
    capacity = min(4 * settings.n_toroidal_transits, cubic.shape[1] // 2)

    def integrate(size):
        one_pitch = jax.vmap(partial(_pitch, size, quad), in_axes=(None, 0, 0, 0, 0, 0))

        def contribution(pitch):
            return (
                one_pitch(pitch, samples[..., 0], cubic, minima, minimum_x, dz).mean()
                / pitch**2
            )

        return jax.lax.map(contribution, pitches).sum()

    integral = jax.lax.cond(
        jnp.all(runs <= 2 * capacity),
        lambda: integrate(capacity),
        lambda: integrate(cubic.shape[1] // 2),
    )
    return dp * integral / (length * 2**1.5 * jnp.pi)


def _nemov_integrands(data, iota_s, current, flux_fn, flux_fn_s, psi_s):
    """DESC's |∇ψ| κ_g, ∂s|B| at fixed PEST angles, K, and well-bottom factor."""
    (
        b,
        r,
        _,
        nu,
        b_s,
        r_s,
        z_s,
        nu_s,
        b_l,
        r_l,
        z_l,
        nu_l,
        b_t,
        r_t,
        z_t,
        nu_t,
        r_ll,
        z_ll,
        nu_ll,
        nu_lt,
        nu_ls,
    ) = data.T
    phi_l, phi_t = 1 - nu_l, -nu_t
    e_l = jnp.stack((r_l, r * phi_l, z_l), axis=-1)
    e_t = jnp.stack((r_t, r * phi_t, z_t), axis=-1)
    e_s = jnp.stack((r_s, -r * nu_s, z_s), axis=-1)
    area = jnp.cross(e_t, e_l)
    jac = jnp.sum(area * e_s, axis=-1)
    speed = jnp.linalg.norm(e_l, axis=-1)
    acceleration = jnp.stack(
        (r_ll - r * phi_l**2, 2 * r_l * phi_l - r * nu_ll, z_ll), axis=-1
    )
    drift = (
        jnp.abs(psi_s)
        * jnp.sign(flux_fn)
        * jnp.sum(jnp.cross(e_l, acceleration) * area, axis=-1)
        / (jac * speed**3 * b)
    )
    # PEST θ = θ_B - ι ν. Radial shifts keep PEST θ and cylindrical φ fixed.
    theta_shift = iota_s * nu
    zeta_shift = (nu_s - theta_shift * phi_t) / phi_l
    b_s_pest = b_s + theta_shift * b_t + zeta_shift * b_l
    nu_l_s = nu_ls + theta_shift * nu_lt + zeta_shift * nu_ll - iota_s * phi_t
    # B^φ = B² φ_l / (G + ι I), so the explicit ∂s B² cancels in K.
    k_over_b = (
        iota_s * (current * phi_l / flux_fn - phi_t)
        - flux_fn_s / flux_fn
        - nu_l_s / phi_l
    )
    e_alpha = e_t - (phi_t / phi_l)[:, None] * e_l
    geometry = (
        jnp.linalg.norm(area, axis=-1)
        * jnp.linalg.norm(e_alpha, axis=-1)
        / jnp.abs(jac)
    )
    # Replacing ρ by s cancels between the radial derivative and |∇s|.
    return jnp.stack((b, drift, b_s_pest / b, k_over_b, geometry), axis=-1), b_l


def _polynomial(coeff, x):
    a, b, c, d = jnp.moveaxis(coeff, -2, 0)
    return a + x * (b + x * (c + x * d))


def _cell_minima(coeff):
    a, b, c, d = jnp.moveaxis(coeff, -1, 0)
    disc = c**2 - 3 * d * b
    root = jnp.sqrt(jnp.where(disc > 0, disc, 1))
    denom = jnp.where(c >= 0, c + root, 3 * d)
    x = jnp.where(c >= 0, -b, root - c) / jnp.where(denom != 0, denom, 1)
    interior = a + x * (b + x * (c + x * d))
    end = a + b + c + d
    valid = (disc > 0) & (x > 0) & (x < 1) & (interior < jnp.minimum(a, end))
    return jnp.where(valid, interior, jnp.minimum(a, end)), jnp.where(valid, x, end < a)


def _root(coeff, pitch):
    """Bracket a Hermite root on [0, 1], then attach its implicit derivative."""
    a, b, c, d = jnp.moveaxis(coeff, -1, 0)

    def step(_, bracket):
        lo, hi = bracket
        mid = (lo + hi) / 2
        same_side = ((a - pitch) > 0) == (
            (a + mid * (b + mid * (c + mid * d)) - pitch) > 0
        )
        return jnp.where(same_side, mid, lo), jnp.where(same_side, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 32, step, (jnp.zeros_like(a), jnp.ones_like(a)))
    x = jax.lax.stop_gradient((lo + hi) / 2)
    slope = b + x * (2 * c + 3 * x * d)
    return x - (a + x * (b + x * (c + x * d)) - pitch) / jnp.where(slope != 0, slope, 1)


def _pitch(size, quad, pitch, field, cubic, minima, minimum_x, dz):
    trapped = field < pitch
    enter = ~trapped[:-1] & trapped[1:]
    leave = trapped[:-1] & ~trapped[1:]
    sentinel = cubic.shape[0]
    left = jnp.nonzero(enter, size=size, fill_value=sentinel)[0]
    # The first exit is incomplete when the line starts trapped.
    right = jnp.nonzero(leave, size=size + 1, fill_value=sentinel)[0][
        jnp.arange(size) + trapped[0]
    ]
    valid = (left < right) & (right < sentinel)
    cells = jnp.where(valid, jnp.stack((left, right)), 0)
    # Use a harmless artificial crossing in padding lanes (including no wells).
    coeff = jnp.where(
        valid[:, None], cubic[cells, :, 0], jnp.array([0.0, 1.0, 0.0, 0.0])
    )
    x0, x1 = _root(coeff, jnp.where(valid, pitch, 0.5))
    half_width = jnp.where(valid, (right - left + x1 - x0) / 2, 0)
    nodes, weights = quad
    t = jnp.pi / 2 * nodes
    q = x0[:, None] + half_width[:, None] * (1 + jnp.sin(t))
    cell_offset = jnp.floor(q).astype(int)
    cell = (cells[0, :, None] + cell_offset).clip(0, sentinel - 1)
    b, drift, b_s, k, _ = _polynomial(
        cubic[cell], (q - cell_offset)[..., None]
    ).transpose(2, 0, 1)
    fraction = b / pitch
    gap = jnp.abs(1 - fraction)
    root = jnp.sqrt(jnp.where(valid[:, None] & (gap > 0), gap, 1))
    measure = (
        half_width[:, None] * dz * (jnp.pi / 2 * jnp.cos(t) * weights) / (b * root)
    )
    drift_measure = measure * (1 - fraction / 2)

    # Segment zero holds the initial incomplete well. Pick each complete well's
    # deepest cubic minimum, using its geometry (not the bounce-averaged one).
    segments = jnp.cumsum(enter)
    in_well = trapped[:-1] | trapped[1:]
    bottom = jax.ops.segment_min(
        jnp.where(in_well, minima, jnp.inf), segments, size + 1
    )
    lowest = in_well & (minima == bottom[segments])
    deepest = jax.ops.segment_min(
        jnp.where(lowest, jnp.arange(sentinel), sentinel), segments, size + 1
    )[1:]
    idx = jnp.where(valid, deepest, 0)
    geometry = _polynomial(cubic[idx], minimum_x[idx, None])[:, -1]
    radial = jnp.sum(drift * drift_measure, axis=-1)
    poloidal = geometry * jnp.sum(b_s * drift_measure + k * measure * root**2, axis=-1)
    angle = jnp.arctan2(
        jnp.abs(radial),
        jnp.where((radial == 0) & (poloidal == 0), 1, jnp.abs(poloidal)),
    )
    return jnp.sum(2 * measure.sum(axis=-1) * angle**2)
