"""Maximum-J proxy from Velasco et al. (2023), doi:10.1088/1741-4326/acfe8a."""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from constellaration.boozer.boozer import BoozerSpectrum

_N_TOROIDAL = 128
_MAX_TEMPERATURE = 1e-3
_ABS_EPSILON = 1e-4


def compute_maximum_j(spectrum: BoozerSpectrum, n_field_periods: int) -> jax.Array:
    """Return dB00/ds − smooth_abs(dBM/ds) over the sampled Boozer interval.

    Use the first and last surfaces and normalize their poloidally averaged
    fields by B00 on the first surface. BM is the smoothed maximum of that
    field minus its B00. The toroidal grid spans one field period.
    """
    if spectrum.s.size < 2:
        raise ValueError("Maximum-J margin requires two distinct Boozer surfaces")

    m, n = spectrum.xm_b, spectrum.xn_b
    endpoints = jnp.array([0, -1])
    cosine = spectrum.bmnc_b[:, endpoints]
    b00 = jnp.sum(jnp.where(((m == 0) & (n == 0))[:, None], cosine, 0), axis=0)
    zeta = 2 * jnp.pi * jnp.arange(_N_TOROIDAL) / (n_field_periods * _N_TOROIDAL)
    phase = n[:, None] * zeta
    field = jnp.cos(phase).T @ jnp.where(m[:, None] == 0, cosine, 0)
    if spectrum.bmns_b is not None:
        # Boozer uses sin(mθ − nζ).
        sine = spectrum.bmns_b[:, endpoints]
        field -= jnp.sin(phase).T @ jnp.where(m[:, None] == 0, sine, 0)

    reference = b00[0]
    delta_s = spectrum.s[-1] - spectrum.s[0]
    normalized_b00 = b00 / reference
    bm = (
        _MAX_TEMPERATURE
        * (
            logsumexp(field / (reference * _MAX_TEMPERATURE), axis=0)
            - jnp.log(_N_TOROIDAL)
        )
        - normalized_b00
    )
    d_b00 = (normalized_b00[-1] - normalized_b00[0]) / delta_s
    d_bm = (bm[-1] - bm[0]) / delta_s
    margin = d_b00 - jnp.sqrt(d_bm**2 + _ABS_EPSILON**2)
    return jnp.where((reference > 0) & (delta_s > 0), margin, jnp.nan)
