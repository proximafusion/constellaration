"""Nemov confinement value and local derivative on a pinned VMEC equilibrium."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from vmecpp import enable_x64  # pyright: ignore[reportAttributeAccessIssue]

from constellaration.mhd import vmec_utils
from constellaration.omnigeneity import gamma_c


def test_pinned_nemov_gamma_c():
    path = Path(__file__).parents[1] / "metrics_references" / "boundary_2" / "wout.nc"
    wout = vmec_utils.vmecppwout_from_wout(vmec_utils.VmecppWOut.from_wout_file(path))
    with enable_x64(True):
        with pytest.raises(ValueError, match="surface labels"):
            gamma_c.make_gamma_c(wout, [1.01])
        s, metric = gamma_c.make_gamma_c(wout, [0.25, 0.5, 0.75, 1.0])
        profile = metric(wout)
        # Fold the PEST map at theta = phi = 0, where Newton would otherwise
        # accept the exact root without noticing its negative Jacobian.
        mode = np.flatnonzero((wout.xm == 1) & (wout.xn == 0))[0]
        folded_lambda = np.zeros_like(wout.lmns)
        folded_lambda[mode, :] = -2.0
        folded = metric(wout.model_copy(update={"lmns": folded_lambda}))
        # Γ_c is dimensionless and must be invariant under global B scaling.
        scaled = metric(wout.model_copy(update={"phi": 2 * wout.phi}))
        rmnc = jnp.asarray(wout.rmnc)

        def evaluate(delta):
            # Vary the major-radius coefficient on the middle surface, away
            # from well-topology changes for this perturbation.
            changed = rmnc.at[0, :].add(delta)
            return metric(wout.model_copy(update={"rmnc": changed}))[1]

        derivative = jax.grad(evaluate)(0.0)
        h = 1e-5
        difference = (evaluate(h) - evaluate(-h)) / (2 * h)

    assert np.all(np.isnan(folded))
    np.testing.assert_array_equal(s, [0.25, 0.5, 0.75, 1.0])
    assert np.isfinite(profile[-1])
    assert profile[-1] > 0
    # DESC versions can disagree on whether near-endpoint spline roots
    # form a complete well; allow the observed finite-trace variation.
    np.testing.assert_allclose(
        profile[:-1], [0.03295613, 0.02369822, 0.02747417], atol=2e-3
    )
    np.testing.assert_allclose(scaled, profile, rtol=1e-10)
    assert abs(derivative) > 1e-3
    assert derivative == pytest.approx(float(difference), rel=5e-4)
