import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import vmecpp
from scipy.special import logsumexp

from constellaration import forward_model, initial_guess, problems
from constellaration.geometry import surface_utils
from constellaration.mhd import (
    ideal_mhd_parameters,
    magnetics_utils,
    turbulent_transport,
    vmec_settings,
    vmec_utils,
)
from tests.equilibrium_reference_test import NAMES, REFERENCES
from tests.utils.vmec_utils_test import (
    assert_directional_derivative,
    grid,
    pinned_case,
    resolved_case,
)


def test_mercier_softmin():
    equilibrium = vmec_utils.VmecppWOut.model_construct(
        DMerc=np.array([-100.0, 2, 3, -100]), phi=np.array([0.0, 2.0])
    )
    value = magnetics_utils.minimum_normalized_mercier_criterion(equilibrium, 0.1)
    assert value is not None
    assert value <= 8
    assert value == pytest.approx(8, abs=1e-10)
    equilibrium.DMerc[1] = -1
    value = magnetics_utils.minimum_normalized_mercier_criterion(equilibrium, 1e-3)
    assert value is not None
    assert value < 0
    equilibrium.DMerc[1] = np.nan
    value = magnetics_utils.minimum_normalized_mercier_criterion(equilibrium, 1e-3)
    assert value is not None
    assert np.isnan(float(value))
    with pytest.raises(ValueError, match="temperature"):
        magnetics_utils.minimum_normalized_mercier_criterion(equilibrium, 0)


def test_filter_isolated_mercier_dips_preserves_adjacent_dips_and_nonfinite():
    profile = jnp.array([-2.0, 3.0, -100.0, 5.0, -4.0, -3.0, 2.0, -1.0, np.nan, -2.0])
    expected = np.asarray(profile).copy()
    expected[2] = 4.0
    filt = jax.jit(magnetics_utils.filter_isolated_mercier_dips)
    np.testing.assert_array_equal(filt(profile), expected)
    np.testing.assert_array_equal(filt(profile[:2]), profile[:2])
    with pytest.raises(ValueError, match="one-dimensional"):
        magnetics_utils.filter_isolated_mercier_dips(profile[None, :])


@vmecpp.enable_x64(True)
def test_filter_isolated_mercier_dips_has_smooth_gate_and_zero_center_gradient():
    def filtered_center(center):
        profile = jnp.stack((0.002, center, 0.004))
        return magnetics_utils.filter_isolated_mercier_dips(profile)[1]

    derivative = jax.jit(jax.grad(filtered_center))
    for center, value, slope in [(-0.002, 0.003, 0), (-0.001, 0.003, 0), (0, 0, 1)]:
        assert filtered_center(center) == pytest.approx(value)
        assert derivative(float(center)) == pytest.approx(slope)
    center, h = -0.0004, 1e-8
    fd = (filtered_center(center + h) - filtered_center(center - h)) / (2 * h)
    assert float(derivative(center)) == pytest.approx(float(fd), rel=1e-7)


def test_beta_peaking_factor():
    equilibrium = vmec_utils.VmecppWOut.model_construct(
        betatotal=0.03, beta_vol=np.array([0.0, 0.09, 0.07])
    )
    assert magnetics_utils.beta_peaking_factor(equilibrium) == pytest.approx(10 / 3)
    equilibrium.betatotal = 0
    peaking = magnetics_utils.beta_peaking_factor(equilibrium)
    assert peaking is not None
    assert np.isnan(float(peaking))
    equilibrium.betatotal = 0.03
    equilibrium.beta_vol = np.array([0.0, 0.09])
    assert magnetics_utils.beta_peaking_factor(equilibrium) is None


def test_metrics_from_real_vmec():
    boundary = initial_guess.generate_nae(
        aspect_ratio=10,
        max_elongation=5,
        rotational_transform=0.75,
        mirror_ratio=0.25,
        n_field_periods=3,
        max_poloidal_mode=1,
        max_toroidal_mode=1,
    )
    mhd = ideal_mhd_parameters.boundary_to_ideal_mhd_parameters(boundary)
    mhd.pressure.coefficients = [3000, -3000]
    settings = forward_model.ConstellarationSettings(
        qi_settings=None, boozer_preset_settings=None, turbulent_settings=None
    )
    wout = vmec_utils.run_vmec(
        boundary, mhd, vmec_settings.vmec_settings_low_fidelity_fixed_boundary(boundary)
    )
    metrics = forward_model.metrics_from_equilibrium(wout, settings)
    assert metrics.volume_averaged_beta == pytest.approx(wout.betatotal)
    assert metrics.beta_peaking_factor == pytest.approx(
        (1.5 * wout.beta_vol[1] - 0.5 * wout.beta_vol[2]) / wout.betatotal
    )
    interior = wout.DMerc[1:-1] * wout.phi[-1] ** 2
    assert metrics.normalized_mercier_profile is not None
    np.testing.assert_allclose(metrics.normalized_mercier_profile, interior, rtol=1e-6)


def _magnetic_values(equilibrium):
    mirror = magnetics_utils.magnetic_mirror_ratio(equilibrium).values
    axis, edge = mirror[0], mirror[-1]
    mercier = magnetics_utils.minimum_normalized_mercier_criterion(equilibrium, 1e-3)
    assert mercier is not None
    return jnp.stack(
        (
            axis,
            edge,
            magnetics_utils.vacuum_well(equilibrium),
            mercier,
        )
    )


@pytest.mark.parametrize("name", NAMES)
def test_magnetic_values(name):
    with vmecpp.enable_x64(True):
        equilibrium = vmec_utils.VmecppWOut.model_construct(**pinned_case(name)[2])
        actual = _magnetic_values(equilibrium)
    expected = json.loads((REFERENCES / name / "metrics.json").read_text())
    hard_mirror = [
        expected["axis_magnetic_mirror_ratio"],
        expected["edge_magnetic_mirror_ratio"],
    ]
    np.testing.assert_array_less(actual[:2], hard_mirror)
    np.testing.assert_allclose(actual[:2], hard_mirror, atol=6e-3, rtol=0)
    interior = np.asarray(equilibrium.DMerc[1:-1]) * float(equilibrium.phi[-1]) ** 2
    mercier = -1e-3 * float(np.asarray(logsumexp(-interior / 1e-3)))
    np.testing.assert_allclose(
        actual[2:], [expected["vacuum_well"], mercier], rtol=1e-10, atol=1e-11
    )


@pytest.mark.parametrize("amplitude", [0.0, 2e-4])
@vmecpp.enable_x64(True)
def test_mirror_ratio_corrects_for_sample_count(amplitude):
    # The sampled B/mean = 1 + amplitude*cos(phi) has symmetric deviations.
    # Its normalized soft extrema are 1 +/- the log-mean-exp of the deviation.
    temperature = 1e-3
    phi = np.linspace(0, np.pi, 6)
    expected = temperature * np.log(
        np.exp(amplitude * np.cos(phi) / temperature).mean()
    )
    for scale in (0.25, 4.0):
        equilibrium = vmec_utils.VmecppWOut.model_construct(
            mpol=1,
            ntor=1,
            nfp=1,
            lasym=False,
            xm_nyq=np.array([0, 0]),
            xn_nyq=np.array([0, 1]),
            bmnc=scale * np.repeat([[1.0], [amplitude]], 3, axis=1),
        )
        actual = magnetics_utils.magnetic_mirror_ratio(equilibrium).values
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


@vmecpp.enable_x64(True)
def test_unsmoothed_mirror_ratio_takes_sampled_extrema():
    # B = 1 + 0.03 cos(phi) - 0.01 cos(2 phi) deviates unequally above and below
    # its mean, unlike a single harmonic.
    phi = np.linspace(0, np.pi, 6)
    samples = 1.0 + 0.03 * np.cos(phi) - 0.01 * np.cos(2 * phi)
    expected = (samples.max() - samples.min()) / (samples.max() + samples.min())
    equilibrium = vmec_utils.VmecppWOut.model_construct(
        mpol=1,
        ntor=1,
        nfp=1,
        lasym=False,
        xm_nyq=np.array([0, 0, 0]),
        xn_nyq=np.array([0, 1, 2]),
        bmnc=np.repeat([[1.0], [0.03], [-0.01]], 3, axis=1),
    )
    actual = magnetics_utils.magnetic_mirror_ratio(equilibrium, temperature=0.0)
    np.testing.assert_allclose(
        actual.values, expected, atol=4 * float(np.finfo(float).eps), rtol=0
    )


def test_magnetic_mirror_ratio_rejects_asymmetric_fields():
    equilibrium = vmec_utils.VmecppWOut.model_construct(lasym=True)
    with pytest.raises(NotImplementedError, match="stellarator-symmetric"):
        magnetics_utils.magnetic_mirror_ratio(equilibrium)


def test_magnetic_gradients():
    with resolved_case() as (template, family, modes):

        def metric(t):
            _, out = family(t)
            return _magnetic_values(
                vmec_utils.VmecppWOut.model_construct(
                    _fields_set=None,
                    **out,
                    **modes,
                    nfp=template.nfp,
                    lasym=False,
                    mpol=template.mpol,
                    ntor=template.ntor,
                )
            )

        assert_directional_derivative(metric)


@pytest.mark.parametrize("name", NAMES)
def test_gradient_length_value(name):
    with vmecpp.enable_x64(True):
        equilibrium = vmec_utils.VmecppWOut.model_construct(**pinned_case(name)[2])
        theta, phi = grid(equilibrium.mpol, equilibrium.ntor, equilibrium.nfp)
        actual = (
            magnetics_utils.normalized_magnetic_gradient_scale_length(
                equilibrium, jnp.stack((theta, phi), axis=-1)
            ).min()
            * equilibrium.nfp
        )
    expected = json.loads((REFERENCES / name / "metrics.json").read_text())
    np.testing.assert_allclose(
        actual, expected["minimum_normalized_magnetic_gradient_scale_length"], rtol=1e-9
    )


def test_refined_minimum_of_quadratic():
    def minimum(x):
        center = jnp.array([x, -0.04])
        seeds = jnp.array([[0.0, 0.0], [0.2, 0.0], [0.0, -0.2]])

        def length(angles):
            return 1.0 + 2 * x + jnp.sum((angles - center) ** 2)

        return magnetics_utils._refined_minimum(length, seeds)

    with vmecpp.enable_x64(True):
        value, derivative = jax.jit(jax.value_and_grad(minimum))(0.06)
    # The moving off-grid minimum has value 1 + 2*x and envelope derivative 2.
    np.testing.assert_allclose(value, 1.12, rtol=1e-12)
    np.testing.assert_allclose(derivative, 2.0, rtol=1e-12)


@vmecpp.enable_x64(False)
def test_refined_gradient_length_at_float32():
    equilibrium = vmec_utils.VmecppWOut.model_construct(**pinned_case("boundary_1")[2])
    theta, _ = grid(equilibrium.mpol, equilibrium.ntor, equilibrium.nfp)
    ntheta, nphi = theta.shape
    points = surface_utils.make_theta_phi_grid(
        2 * (ntheta - 1), 4 * (nphi - 1), 2 * np.pi / equilibrium.nfp
    )
    length = magnetics_utils.minimum_normalized_magnetic_gradient_scale_length(
        equilibrium, points
    )
    np.testing.assert_allclose(length * equilibrium.nfp, 6.04815812, rtol=2e-5)


def test_gradient_length_derivative():
    with resolved_case() as (template, family, modes):
        theta, phi = grid(template.mpol, template.ntor, template.nfp)

        def metric(t):
            _, out = family(t)
            return (
                magnetics_utils.minimum_normalized_magnetic_gradient_scale_length(
                    vmec_utils.VmecppWOut.model_construct(
                        _fields_set=None, **out, **modes
                    ),
                    jnp.stack((theta, phi), axis=-1),
                )
                * template.nfp
            )

        assert_directional_derivative(metric)


@pytest.mark.parametrize("name", NAMES)
def test_flux_compression_value(name):
    with vmecpp.enable_x64(True):
        _, settings, wout, _ = pinned_case(name)
        transport = settings.turbulent_settings
        assert transport is not None
        actual = (
            turbulent_transport.compute_flux_compression_in_regions_of_bad_curvature(
                vmec_utils.VmecppWOut.model_construct(**wout), transport
            )
        )
    expected = json.loads((REFERENCES / name / "metrics.json").read_text())
    # Cubic local interpolation and a smooth zero-drift contour replace the hard mask.
    np.testing.assert_allclose(
        actual, expected["flux_compression_in_regions_of_bad_curvature"], atol=0.003
    )


def test_flux_compression_gradient():
    with resolved_case() as (template, family, modes):
        settings = turbulent_transport.IdealMHDTurbulentTransportMetricsSettings(
            normalized_toroidal_flux=np.array([0.49]),
            n_field_lines=29,
            n_toroidal_points=32,
        )

        compression = (
            turbulent_transport.compute_flux_compression_in_regions_of_bad_curvature
        )  # noqa: E501

        def metric(t):
            _, out = family(t)
            return compression(
                vmec_utils.VmecppWOut.model_construct(
                    _fields_set=None, **out, **modes, nfp=template.nfp, lasym=False
                ),
                settings,
            )

        # At low iota, long field lines amplify changes in toroidal angle.
        assert_directional_derivative(metric, steps=(2e-5, 1e-5))


def test_evaluator_flux_compression_is_invariant_to_half_period_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = initial_guess.generate_nae(
        aspect_ratio=10,
        max_elongation=5,
        rotational_transform=0.75,
        mirror_ratio=0.25,
        n_field_periods=3,
        max_poloidal_mode=1,
        max_toroidal_mode=1,
    )
    sign = np.where(boundary.toroidal_modes % 2, -1, 1)
    shifted = boundary.model_copy(
        update=dict(r_cos=boundary.r_cos * sign, z_sin=boundary.z_sin * sign)
    )
    settings = forward_model.ConstellarationSettings(
        qi_settings=None, boozer_preset_settings=None
    )
    monkeypatch.setattr(
        forward_model.ConstellarationSettings,
        "default_high_fidelity_skip_qi",
        staticmethod(lambda: settings),
    )
    results = []
    evaluate = forward_model.metrics_from_equilibrium

    def record_metrics(equilibrium, settings, qi_target_fields=None):
        metrics = evaluate(equilibrium, settings, qi_target_fields)
        results.append((metrics, equilibrium))
        return metrics

    monkeypatch.setattr(forward_model, "metrics_from_equilibrium", record_metrics)
    problem = problems.GeometricalProblem()
    assert problem.evaluate(boundary) == problem.evaluate(shifted)
    (original_metrics, original_equilibrium), (
        shifted_metrics,
        shifted_equilibrium,
    ) = results
    assert original_metrics.flux_compression_in_regions_of_bad_curvature is not None
    assert shifted_metrics.flux_compression_in_regions_of_bad_curvature is not None
    np.testing.assert_allclose(
        original_metrics.flux_compression_in_regions_of_bad_curvature,
        shifted_metrics.flux_compression_in_regions_of_bad_curvature,
        rtol=0,
        atol=8 * np.finfo(float).eps,
    )
    np.testing.assert_array_equal(original_equilibrium.rmnc, shifted_equilibrium.rmnc)
    np.testing.assert_array_equal(original_equilibrium.zmns, shifted_equilibrium.zmns)
