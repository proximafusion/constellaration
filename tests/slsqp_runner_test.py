from contextlib import redirect_stdout
from io import StringIO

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
        spectral_width_weight=0.0 if with_pressure else 0.25,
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
        # Both free m=1 coefficients start at one; R00 is unpenalized.
        assert result.fun == pytest.approx(10.0 + 2 * config.spectral_width_weight)
        np.testing.assert_allclose(
            result.jac, 2 * config.spectral_width_weight * np.exp(-1.0), rtol=1e-6
        )


def test_slsqp_reports_accepted_iterates_not_line_search_trials(monkeypatch):
    boundary = surface_rz_fourier.SurfaceRZFourier(
        r_cos=np.array([[10.0], [1.0]]), z_sin=np.array([[0.0], [1.0]])
    )
    config = settings.OptimizationSettings(
        optimizer_settings=settings.ScipyMinimizeSettings(
            method="SLSQP", options={"disp": True}
        ),
        forward_model_settings=forward_model.ConstellarationSettings(),
        max_poloidal_mode=1,
        max_toroidal_mode=0,
        infinity_norm_spectrum_scaling=1.0,
    )
    monkeypatch.setattr(
        slsqp_runner.differentiable_forward_model,
        "make_forward_model",
        lambda *_: lambda design: design,
    )

    def offset(surface):
        return jnp.stack((surface.r_cos[1, 0] - 1, surface.z_sin[1, 0] - 1))

    target = jnp.array([5.0, -3.0])

    def objective_constraints(design):
        point = offset(design.boundary) / jnp.exp(-1.0)
        objective = jnp.sum((point - target) ** 2) - jnp.sum(target**2)
        return objective, jnp.array([-point.sum()])

    trial_points = []
    minimize = slsqp_runner.optimize.minimize

    def record_trials(*args, callback, **kwargs):
        def record(x):
            trial_points.append(np.copy(x))
            callback(x)

        return minimize(*args, callback=record, **kwargs)

    monkeypatch.setattr(slsqp_runner.optimize, "minimize", record_trials)
    output = StringIO()
    with redirect_stdout(output):
        _, result = slsqp_runner.run(
            problems.Design(boundary=boundary), config, objective_constraints
        )
    assert result.success
    logs = [
        line.split("|")[1:]
        for line in output.getvalue().splitlines()
        if line.startswith("SLSQP |")
    ]
    assert [label.strip() for label, _ in logs] == ["initial", "accepted 1", "final"]
    objectives = [
        float(details.split("objective=")[1].split()[0]) for _, details in logs
    ]
    np.testing.assert_allclose(objectives, [0.0, -34.0, -34.0], atol=1e-5)
    # The first callback point is an overshooting trial rejected by the line search.
    np.testing.assert_allclose(trial_points[0] - trial_points[-1], target, atol=1e-5)
