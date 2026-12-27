import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp
from vmecpp import enable_x64

from constellaration.boozer.boozer import BoozerSpectrum
from constellaration.omnigeneity.maximum_j import compute_maximum_j


def _spectrum():
    return BoozerSpectrum(
        xm_b=jnp.array([0, 0, 0, 1]),
        xn_b=jnp.array([0, 5, 10, 5]),
        s=jnp.array([0.17, 0.41, 0.81]),
        iota=jnp.zeros(3),
        bmnc_b=jnp.array(
            [[2.0, 9.0, 2.2], [0.2, 0.9, 0.25], [0.03, 0, 0.04], [9, 9, 7]]
        ),
        bmns_b=jnp.array([[0, 0, 0], [0.05, 0.0, 0.08], [0, 0, 0], [8, 8, 5]]),
    )


def test_constant_field_uses_actual_radial_interval():
    with enable_x64(True):
        spectrum = _spectrum()
        constant = spectrum._replace(bmnc_b=spectrum.bmnc_b.at[1:].set(0), bmns_b=None)
        expected = (2.2 - 2.0) / (2.0 * (0.81 - 0.17)) - 1e-4
        assert compute_maximum_j(constant, 5) == pytest.approx(expected, abs=1e-13)
        changed_s = constant._replace(s=jnp.array([0.27, 0.41, 0.59]))
        expected = (2.2 - 2.0) / (2.0 * (0.59 - 0.27)) - 1e-4
        assert compute_maximum_j(changed_s, 5) == pytest.approx(expected, abs=1e-13)


def test_ripple_and_half_field_period_shift():
    with enable_x64(True):
        spectrum = _spectrum()
        phase = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        field = (
            np.array([2.0, 2.2])
            + np.cos(phase)[:, None] * np.array([0.2, 0.25])
            + np.cos(2 * phase)[:, None] * np.array([0.03, 0.04])
            - np.sin(phase)[:, None] * np.array([0.05, 0.08])
        ) / 2.0
        bm = 1e-3 * (logsumexp(field / 1e-3, axis=0) - np.log(128)) - [1.0, 1.1]
        expected = 0.1 / 0.64 - np.hypot((bm[1] - bm[0]) / 0.64, 1e-4)
        result = compute_maximum_j(spectrum, 5)
        assert result == pytest.approx(expected, abs=1e-13)
        sign = jnp.where((spectrum.xn_b // 5) % 2, -1, 1)[:, None]
        assert spectrum.bmns_b is not None
        shifted = spectrum._replace(
            bmnc_b=sign * spectrum.bmnc_b, bmns_b=sign * spectrum.bmns_b
        )
        assert compute_maximum_j(shifted, 5) == pytest.approx(float(result), abs=1e-13)
        scaled = spectrum._replace(
            bmnc_b=3 * spectrum.bmnc_b, bmns_b=3 * spectrum.bmns_b
        )
        assert compute_maximum_j(scaled, 5) == pytest.approx(float(result), abs=1e-13)


def test_gradient_matches_finite_differences():
    with enable_x64(True):
        spectrum = _spectrum()
        direction = jnp.array(
            [[0.3, 0.2, -0.5], [0.1, 0.0, -0.2], [0, 0, 0], [0, 0, 0]]
        )

        def margin(t):
            changed = spectrum._replace(bmnc_b=spectrum.bmnc_b + t * direction)
            return compute_maximum_j(changed, 5)

        h = 1e-5
        expected = (margin(h) - margin(-h)) / (2 * h)
        np.testing.assert_allclose(jax.jit(jax.grad(margin))(0.0), expected, rtol=1e-7)
