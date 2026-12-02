"""Piecewise-differentiable Nemov Γ_c regression tests."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from vmecpp import enable_x64

from constellaration.mhd import vmec_utils
from constellaration.omnigeneity import gamma_c


def test_bounce_root_derivative():
    with enable_x64(True):
        # B(x) = 1 + x², so dx/dp = 1/(2 sqrt(p - 1)).
        coeff = jnp.array([1.0, 0.0, 1.0, 0.0])
        x, grad = jax.value_and_grad(lambda p: gamma_c._root(coeff, p))(1.25)
    assert x == pytest.approx(0.5)
    assert grad == pytest.approx(1.0)


def test_pinned_profile_and_gradient():
    path = Path(__file__).parents[1] / "metrics_references" / "boundary_2" / "wout.nc"
    wout = vmec_utils.VmecppWOut.from_wout_file(path)
    resolution = gamma_c.GammaCSettings(n_field_lines=8)
    with enable_x64(True):
        s, metric = gamma_c.make_gamma_c(wout, [0.75, 0.25, 0.5], resolution)
        profile = metric(wout)
        # Perturb one magnetic harmonic so the bounce points and pitch grid
        # move, without crossing a discrete well-topology change.
        bmnc = jnp.asarray(wout.bmnc)

        def evaluate(delta):
            changed = bmnc.at[1, 1:].add(delta)
            return metric(wout.model_copy(update={"bmnc": changed})).mean()

        derivative = jax.grad(evaluate)(0.0)
        h = 1e-6
        difference = (evaluate(h) - evaluate(-h)) / (2 * h)

    np.testing.assert_allclose(s, [0.75, 0.25, 0.5051020408163265])
    np.testing.assert_allclose(profile, [0.02924780, 0.02600574, 0.02516699], rtol=2e-5)
    assert abs(derivative) > 1e-3
    assert derivative == pytest.approx(float(difference), rel=2e-4)
