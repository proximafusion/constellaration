"""Nemov confinement value and local derivative on a pinned VMEC equilibrium."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pydantic
import pytest
from vmecpp import enable_x64  # pyright: ignore[reportAttributeAccessIssue]

from constellaration.mhd import vmec_utils
from constellaration.omnigeneity import gamma_c


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pest_root_uses_implicit_derivative(dtype):
    with enable_x64(True):
        target = jnp.asarray(1.0, dtype=dtype)

        def invert(amplitude):
            return gamma_c._invert_pest(
                target, jnp.atleast_1d(amplitude), jnp.ones(1, dtype=dtype), 0
            )

        amplitude = jnp.asarray(0.95, dtype=dtype)
        (theta, converged), derivative = jax.jit(
            jax.value_and_grad(invert, has_aux=True)
        )(amplitude)
        assert converged
        assert theta + amplitude * jnp.sin(theta) == pytest.approx(1.0)
        assert derivative == pytest.approx(
            float(-jnp.sin(theta) / (1 + amplitude * jnp.cos(theta))), rel=1e-6
        )


def test_soft_field_extrema_bound():
    field = jnp.linspace(0.5, 1.5, 128)
    lo, hi = gamma_c._soft_field_extrema(field)
    tolerance = 1e-4 * field.mean()
    assert 0 < lo - field.min() <= tolerance
    assert 0 < field.max() - hi <= tolerance
    np.testing.assert_allclose(gamma_c._soft_field_extrema(2 * field), (2 * lo, 2 * hi))


def test_soft_well_geometry_blends_two_equal_minima():
    from interpax import CubicHermiteSpline

    with enable_x64(True):
        phi = jnp.linspace(0, 4, 30)
        x = phi - 2
        geometry = phi[None, None, :]
        start = jnp.zeros((1, 1, 1, 2))
        end = start.at[..., 0].set(4)

        def evaluate(tilt):
            b = 1 + (x**2 - 1) ** 2 / 16 + tilt * x
            db = x * (x**2 - 1) / 4 + tilt
            coefficients = CubicHermiteSpline(phi, b, db, check=False).c.T
            return gamma_c._soft_well_geometry(
                coefficients[None, None],
                geometry,
                (start, end),
                jnp.array([[1.5]]),
                phi,
            )[0, 0, 0, 0]

        value, slope = jax.jit(jax.value_and_grad(evaluate))(0.0)
        h = 1e-7
        assert value == pytest.approx(2.0)
        assert slope < 0
        assert slope == pytest.approx(
            float((evaluate(h) - evaluate(-h)) / (2 * h)), rel=1e-4
        )


@pytest.mark.parametrize("surfaces", [(), (0.0,), (1.01,), (float("nan"),)])
def test_gamma_c_settings_reject_invalid_surface_labels(surfaces):
    with pytest.raises(pydantic.ValidationError, match="gamma_c_surfaces"):
        gamma_c.GammaCSettings(gamma_c_surfaces=surfaces)


def test_pinned_nemov_gamma_c():
    path = Path(__file__).parents[1] / "metrics_references" / "boundary_2" / "wout.nc"
    wout = vmec_utils.vmecppwout_from_wout(vmec_utils.VmecppWOut.from_wout_file(path))
    with enable_x64(True):
        settings = gamma_c.GammaCSettings(gamma_c_surfaces=(0.25, 0.5, 0.75, 1.0))
        s, metric = gamma_c.make_gamma_c(wout, settings)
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
        profile[:-1], [0.0281609, 0.0248970, 0.0275996], atol=2e-3
    )
    np.testing.assert_allclose(scaled, profile, rtol=1e-10)
    assert abs(derivative) > 1e-3
    assert derivative == pytest.approx(float(difference), rel=5e-4)


def test_pinned_velasco_gamma_c():
    path = Path(__file__).parents[1] / "metrics_references" / "boundary_2" / "wout.nc"
    wout = vmec_utils.vmecppwout_from_wout(vmec_utils.VmecppWOut.from_wout_file(path))
    with enable_x64(True):
        settings = gamma_c.GammaCSettings(
            Nemov=False,
            n_field_lines=8,
            n_toroidal_points=64,
            n_pitch_angles=12,
            n_bounce_quadrature_points=12,
            n_extrema_points=32,
        )
        _, metric = gamma_c.make_gamma_c(wout, settings)
        value = metric(wout)
        scaled = metric(wout.model_copy(update={"phi": 2 * wout.phi}))

        def evaluate(delta):
            changed = jnp.asarray(wout.rmnc).at[0, :].add(delta)
            return metric(wout.model_copy(update={"rmnc": changed}))[0]

        derivative = jax.grad(evaluate)(0.0)
        h = 1e-5
        finite_difference = (evaluate(h) - evaluate(-h)) / (2 * h)

    np.testing.assert_allclose(value, [0.00986548], rtol=2e-2)
    np.testing.assert_allclose(scaled, value, rtol=1e-10)
    assert abs(derivative) > 1e-3
    assert derivative == pytest.approx(float(finite_difference), rel=5e-4)
