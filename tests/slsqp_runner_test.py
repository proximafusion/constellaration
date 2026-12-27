import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from constellaration import forward_model, problems
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import pressure_profile
from constellaration.optimization import settings, slsqp_runner


@pytest.mark.parametrize("with_pressure", [False, True])
def test_slsqp_design_coordinates(monkeypatch, with_pressure):
    boundary = surface_rz_fourier.SurfaceRZFourier(
        r_cos=np.array([[10.0], [1.0]]), z_sin=np.array([[0.0], [1.0]])
    )
    pressure = (
        pressure_profile.IntegratedBernsteinProfile(
            axis_pressure=3000, gradient_logits=(0.1,)
        )
        if with_pressure
        else None
    )
    initial = problems.Design(boundary=boundary, pressure=pressure)
    config = settings.OptimizationSettings(
        optimizer_settings=settings.ScipyMinimizeSettings(method="SLSQP", options={}),
        forward_model_settings=forward_model.ConstellarationSettings(),
        max_poloidal_mode=1,
        max_toroidal_mode=0,
        infinity_norm_spectrum_scaling=1.0,
        log_axis_pressure_scaling=2,
        pressure_gradient_logits_scaling=3,
    )
    monkeypatch.setattr(
        slsqp_runner.differentiable_forward_model,
        "make_forward_model",
        lambda *_: lambda design: design,
    )

    def objective_constraints(design):
        if design.pressure is None:
            return design.boundary.r_cos[0, 0], jnp.array([-1.0])
        return (
            -design.pressure.axis_pressure,
            jnp.array(design.pressure.gradient_logits),
        )

    def minimize(*, x0, fun, jac, constraints, **_):
        x = x0.copy()
        assert len(x) == (4 if with_pressure else 2)
        if with_pressure:
            x[-2:] = [0.2, 0.1]
            np.testing.assert_allclose(jac(x)[-1], 2 * fun(x))
            np.testing.assert_allclose(constraints["jac"](x)[0, -2:], [-3.0, 0.0])
        return OptimizeResult(x=x, fun=fun(x), jac=jac(x))

    monkeypatch.setattr(slsqp_runner.optimize, "minimize", minimize)
    candidate, result = slsqp_runner.run(initial, config, objective_constraints)
    if with_pressure:
        assert candidate.pressure is not None
        assert candidate.pressure.axis_pressure == pytest.approx(3000 * np.exp(0.2))
        assert candidate.pressure.gradient_logits[0] == pytest.approx(0.7)
        assert result.fun == pytest.approx(-float(candidate.pressure.axis_pressure))
    else:
        assert candidate.pressure is None
