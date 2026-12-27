"""Pinned legacy VMEC++, BOOZ_XFORM and benchmark metrics.

The legacy files were generated on the fixture PR (#148) with VMEC++ 0.5.4
and booz-xform 0.0.9: python -m tests.equilibrium_reference_test
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import vmecpp

from constellaration import forward_model, initial_guess
from constellaration.boozer import boozer
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import ideal_mhd_parameters, vmec_settings, vmec_utils
from constellaration.omnigeneity import qi, qi_distance

REFERENCES = Path(__file__).parent / "metrics_references"
NAMES = ("boundary_1", "boundary_2", "finite_beta")


def reference_inputs(
    name: str,
) -> tuple[
    surface_rz_fourier.SurfaceRZFourier,
    ideal_mhd_parameters.IdealMHDParameters,
    forward_model.ConstellarationSettings,
]:
    root = REFERENCES / name
    settings = json.loads((root / "settings.json").read_text())
    settings["turbulent_settings"]["normalized_toroidal_flux"] = np.array(
        settings["turbulent_settings"]["normalized_toroidal_flux"]
    )
    return (
        surface_rz_fourier.SurfaceRZFourier.model_validate_json(
            (root / "boundary.json").read_text()
        ),
        ideal_mhd_parameters.IdealMHDParameters.model_validate_json(
            (root / "mhd.json").read_text()
        ),
        forward_model.ConstellarationSettings.model_validate(settings),
    )


def regenerate() -> None:
    source = Path(__file__).parent / "geometry" / "test_data"
    for name in NAMES:
        root = REFERENCES / name
        root.mkdir(parents=True, exist_ok=True)
        if name == "finite_beta":
            # Seed from tests/mhd/finite_beta_metrics_test.py.
            boundary = initial_guess.generate_nae(
                aspect_ratio=10,
                max_elongation=5,
                rotational_transform=0.75,
                mirror_ratio=0.25,
                n_field_periods=3,
                max_poloidal_mode=1,
                max_toroidal_mode=1,
            )
        else:
            boundary = surface_rz_fourier.SurfaceRZFourier.model_validate_json(
                (source / f"test_{name}.json").read_text()
            )
        mhd = ideal_mhd_parameters.boundary_to_ideal_mhd_parameters(boundary)
        if name == "finite_beta":
            mhd.pressure.coefficients = [3000, -3000]
        settings = forward_model.ConstellarationSettings(
            vmec_preset_settings=vmec_settings.VmecPresetSettings(
                fidelity="from_boundary_resolution"
            ),
            qi_settings=qi.QISettings(),
        )
        wout = vmec_utils.run_vmec(
            boundary,
            mhd,
            vmec_settings.create_vmec_settings_from_preset(
                boundary, settings.vmec_preset_settings
            ),
        )
        metrics = forward_model.metrics_from_equilibrium(wout, settings)
        assert settings.boozer_preset_settings is not None
        transform = boozer.run_boozer(
            wout,
            boozer.create_boozer_settings_from_equilibrium_resolution(
                wout, settings.boozer_preset_settings
            ),
        )
        for key, value in (
            ("boundary", boundary),
            ("mhd", mhd),
            ("settings", settings),
            ("metrics", metrics),
        ):
            (root / f"{key}.json").write_text(
                json.dumps(value.model_dump(), indent=4, default=lambda x: x.tolist())
                + "\n"
            )
        wout.save(root / "wout.nc")
        spectra: dict[str, Any] = {
            key: value
            for key, value in transform
            if isinstance(value, np.ndarray) and key.endswith("_b")
        }
        np.savez_compressed(root / "boozer.npz", **spectra)


@vmecpp.enable_x64(True)
def test_metrics_skip_boozer_when_qi_is_not_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_transform(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Boozer transform should not run without either QI setting")

    monkeypatch.setattr(boozer, "make_transform", unexpected_transform)
    settings = forward_model.ConstellarationSettings(turbulent_settings=None)
    wout = vmec_utils.vmecppwout_from_wout(
        vmec_utils.VmecppWOut.from_wout_file(REFERENCES / "boundary_1" / "wout.nc")
    )
    metrics = forward_model.metrics_from_equilibrium(wout, settings)
    assert metrics.qi is None
    assert metrics.qi_dudt is None
    assert metrics.maximum_j is None
    assert metrics.qi_distance_evaluations is None


@vmecpp.enable_x64(True)
def test_metrics_report_the_qi_distance_without_goodman_qi(monkeypatch) -> None:
    spectra = []
    evaluate = qi_distance.evaluate_qi_distance

    def record_fit(spectrum, n_field_periods, settings):
        spectra.append(spectrum)
        return evaluate(spectrum, n_field_periods, settings)

    monkeypatch.setattr(qi_distance, "evaluate_qi_distance", record_fit)
    _, _, settings = reference_inputs("boundary_1")
    settings.qi_settings = None
    settings.qi_distance_settings = qi_distance.QIDistanceEvaluationSettings()
    wout = vmec_utils.vmecppwout_from_wout(
        vmec_utils.VmecppWOut.from_wout_file(REFERENCES / "boundary_1" / "wout.nc")
    )
    metrics = forward_model.metrics_from_equilibrium(wout, settings)
    assert metrics.qi is None
    assert metrics.maximum_j is None
    assert settings.boozer_preset_settings is not None
    settings.boozer_preset_settings.normalized_toroidal_flux = [0.0, 1.0]
    with_inner = forward_model.metrics_from_equilibrium(wout, settings)
    assert with_inner.maximum_j is not None
    assert np.isfinite(with_inner.maximum_j)
    # Check surface selection before the nonlinear fit amplifies batching roundoff.
    single, batched = spectra
    np.testing.assert_array_equal(single.xm_b, batched.xm_b)
    np.testing.assert_array_equal(single.xn_b, batched.xn_b)
    np.testing.assert_allclose(single.bmnc_b, batched.bmnc_b, rtol=1e-12, atol=1e-14)
    assert single.iota == batched.iota
    assert metrics.qi_dudt is not None
    assert with_inner.qi_dudt == pytest.approx(metrics.qi_dudt, rel=1e-6)
    evaluations = with_inner.qi_distance_evaluations
    assert evaluations is not None
    [evaluation] = evaluations
    solution = evaluation.solution
    assert isinstance(solution.field, qi_distance.DudtQIField)
    assert solution.field.bounded
    assert solution.converged
    assert solution.orientation_preserved
    assert with_inner.qi_dudt == solution.distance
    restored = forward_model.ConstellarationMetrics.model_validate_json(
        with_inner.to_reporting_metrics().model_dump_json()
    )
    assert restored.qi_distance_evaluations is not None
    for actual, expected in zip(restored.qi_distance_evaluations, evaluations):
        assert isinstance(actual.solution.field, qi_distance.DudtQIField)
        assert isinstance(expected.solution.field, qi_distance.DudtQIField)
        np.testing.assert_array_equal(
            actual.solution.field.midpoint_modes, expected.solution.field.midpoint_modes
        )
        assert actual.solution.status == expected.solution.status
        assert actual.seed_runs == expected.seed_runs


@vmecpp.enable_x64(True)
def test_metrics_measure_the_qi_distance_to_given_target_fields() -> None:
    _, _, settings = reference_inputs("boundary_1")
    settings.qi_settings = None
    settings.qi_distance_settings = qi_distance.QIDistanceEvaluationSettings()
    wout = vmec_utils.vmecppwout_from_wout(
        vmec_utils.VmecppWOut.from_wout_file(REFERENCES / "boundary_1" / "wout.nc")
    )
    fitted = forward_model.metrics_from_equilibrium(wout, settings)
    assert fitted.qi_dudt is not None
    assert fitted.qi_distance_evaluations is not None
    fields = [
        evaluation.solution.field for evaluation in fitted.qi_distance_evaluations
    ]

    assert settings.boozer_preset_settings is not None
    settings.boozer_preset_settings.normalized_toroidal_flux = [0.0, 1.0]
    metrics = forward_model.metrics_from_equilibrium(
        wout, settings, qi_target_fields=fields
    )
    assert metrics.maximum_j is not None
    assert np.isfinite(metrics.maximum_j)
    assert metrics.qi_distance_evaluations is None
    assert metrics.qi_dudt == pytest.approx(fitted.qi_dudt, rel=1e-10)
    jacobian = metrics.qi_target_mapping_jacobian
    assert jacobian is not None
    assert min(jacobian) >= (
        settings.qi_distance_settings.solve.mapping_jacobian_margin - 1e-9
    )
    with pytest.raises(
        ValueError, match="one QI target field for the last Boozer surface"
    ):
        forward_model.metrics_from_equilibrium(
            wout, settings, qi_target_fields=fields * 2
        )


@pytest.mark.parametrize("name", NAMES)
@vmecpp.enable_x64(True)
def test_reference_metrics(name: str) -> None:
    root = REFERENCES / name
    expected = forward_model.ConstellarationMetrics.model_validate_json(
        (root / "metrics.json").read_text()
    )
    _, _, settings = reference_inputs(name)
    wout = vmec_utils.vmecppwout_from_wout(
        vmec_utils.VmecppWOut.from_wout_file(root / "wout.nc")
    )
    assert settings.magnetic_mirror_temperature == 1e-3
    settings.magnetic_mirror_temperature = 0.0
    actual = forward_model.metrics_from_equilibrium(wout, settings)
    actual_values, expected_values = actual.model_dump(), expected.model_dump()
    # Legacy fixtures only stored the reduced Mercier metric.
    expected_values.pop("normalized_mercier_profile")
    np.testing.assert_allclose(
        actual_values.pop("normalized_mercier_profile"),
        wout.DMerc[1:-1] * wout.phi[-1] ** 2,
    )
    # The legacy settings leave the optional diagnostics disabled.
    for key in (
        "maximum_j",
        "qi_dudt",
        "qi_distance_evaluations",
        "qi_target_mapping_jacobian",
    ):
        assert actual_values.pop(key) is None
        assert expected_values.pop(key) is None
    # The outer-surface poloidal origin can shift, and the height maximum is
    # now refined between quadrature points rather than rounded to the grid.
    key = "average_triangularity"
    assert actual_values.pop(key) == pytest.approx(expected_values.pop(key), abs=0.03)
    # Continuous section quadrature replaces the legacy polygon fit.
    key = "max_elongation"
    assert actual_values.pop(key) == pytest.approx(expected_values.pop(key), rel=0.045)
    # Smooth bounce crossings and nested shuffling replace the hard QI contours.
    key = "qi"
    assert actual_values.pop(key) == pytest.approx(expected_values.pop(key), rel=0.004)
    # Local cubic interpolation and a smooth mask replace the legacy hard mask.
    key = "flux_compression_in_regions_of_bad_curvature"
    assert actual_values.pop(key) == pytest.approx(expected_values.pop(key), abs=0.003)
    # Newton refinement can lower the legacy sampled minimum.
    key = "minimum_normalized_magnetic_gradient_scale_length"
    assert 0 < actual_values.pop(key) <= expected_values.pop(key) * (1 + 3e-5)
    assert actual_values == pytest.approx(expected_values, rel=3e-5, abs=1e-8)


if __name__ == "__main__":
    regenerate()
