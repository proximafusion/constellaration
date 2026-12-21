import json
import pathlib

import numpy as np
import pydantic
import pytest

from constellaration.geometry import (
    neutron_wall_load,
    radial_profile,
    surface_rz_fourier,
)
from constellaration.mhd import flux_power_series, ideal_mhd_parameters
from constellaration.mhd import vmec_settings as vmec_settings_module
from constellaration.mhd import vmec_utils

_TEST_DATA = pathlib.Path(__file__).parent / "test_data"
_WOUT_PATH = (
    pathlib.Path(__file__).parents[1] / "utils" / "huggingface_dataset_wout.json"
)


@pytest.fixture(scope="module")
def dataset_equilibrium() -> vmec_utils.VmecppWOut:
    """A VMEC++ equilibrium from the dataset (NFP = 2, R0 ~ 1 m, a ~ 0.1 m)."""
    return vmec_utils.VmecppWOut.model_validate_json(_WOUT_PATH.read_text())


@pytest.fixture(scope="module")
def test_boundary_equilibrium() -> (
    tuple[vmec_utils.VmecppWOut, surface_rz_fourier.SurfaceRZFourier]
):
    """A VMEC++ equilibrium (NFP = 3) of `test_boundary_1.json`, and its boundary."""
    boundary = surface_rz_fourier.SurfaceRZFourier.model_validate(
        json.loads((_TEST_DATA / "test_boundary_1.json").read_text())
    )
    equilibrium = vmec_utils.run_vmec(
        boundary=boundary,
        mhd_parameters=ideal_mhd_parameters.boundary_to_ideal_mhd_parameters(boundary),
        vmec_settings=vmec_settings_module.create_vmec_settings_from_preset(
            boundary,
            settings=vmec_settings_module.VmecPresetSettings(fidelity="low_fidelity"),
        ),
    )
    return equilibrium, boundary


def _circular_equilibrium(
    template: vmec_utils.VmecppWOut,
    major_radius: float,
    minor_radius: float,
    shift: float = 0.0,
    n_surfaces: int = 51,
) -> vmec_utils.VmecppWOut:
    """An axisymmetric equilibrium with circular flux surfaces of radius a sqrt(s)
    centred at R0 + shift (1 - s), so that the magnetic axis is at R0 + shift.

    Only the fields that `compute_neutron_wall_load` reads are replaced. The enclosed
    volume is exact (Pappus): V(s) = 2 pi^2 a^2 s (R0 + shift (1 - s)).
    """
    s = np.linspace(0.0, 1.0, n_surfaces)
    radius = minor_radius * np.sqrt(s)
    volume = 2 * np.pi**2 * minor_radius**2 * s * (major_radius + shift * (1 - s))
    vp = np.concatenate(([0.0], np.diff(volume) * (n_surfaces - 1))) / (4 * np.pi**2)
    return template.model_copy(
        update={
            "nfp": 1,
            "ns": n_surfaces,
            "mnmax": 2,
            "lasym": False,
            "xm": np.array([0, 1]),
            "xn": np.array([0, 0]),
            "rmnc": np.stack((major_radius + shift * (1 - s), radius)),
            "zmns": np.stack((np.zeros(n_surfaces), radius)),
            "vp": vp,
            "Aminor_p": minor_radius,
        }
    )


def _exact_shifted_circle_rho(
    xyz: np.ndarray, major_radius: float, minor_radius: float, shift: float
) -> np.ndarray:
    """sqrt(V(s) / V(1)) of the flux surface through each point of
    `_circular_equilibrium`, from (R - R0 - shift (1 - s))^2 + Z^2 = a^2 s."""
    offset = np.hypot(xyz[:, 0], xyz[:, 1]) - major_radius - shift
    quadratic = shift**2
    linear = 2 * offset * shift - minor_radius**2
    constant = offset**2 + xyz[:, 2] ** 2
    s = (-linear - np.sqrt(linear**2 - 4 * quadratic * constant)) / (2 * quadratic)
    volume = s * (major_radius + shift * (1 - s))
    return np.sqrt(volume / major_radius)


def _circular_torus(
    major_radius: float, minor_radius: float
) -> surface_rz_fourier.SurfaceRZFourier:
    r_cos = np.array([[0.0, major_radius, 0.0], [0.0, minor_radius, 0.0]])
    z_sin = np.array([[0.0, 0.0, 0.0], [0.0, minor_radius, 0.0]])
    return surface_rz_fourier.SurfaceRZFourier(r_cos=r_cos, z_sin=z_sin)


def _scaled_about_centre(
    surface: surface_rz_fourier.SurfaceRZFourier, factor: float
) -> surface_rz_fourier.SurfaceRZFourier:
    """Scale every cross section about its centre (the m = 0 part)."""
    r_cos = surface.r_cos.copy()
    z_sin = surface.z_sin.copy()
    r_cos[1:] *= factor
    z_sin[1:] *= factor
    return surface_rz_fourier.SurfaceRZFourier(
        r_cos=r_cos, z_sin=z_sin, n_field_periods=surface.n_field_periods
    )


def _settings(**kwargs) -> neutron_wall_load.NeutronWallLoadSettings:
    return neutron_wall_load.NeutronWallLoadSettings(**kwargs)


def test_normalized_effective_radius_follows_shifted_flux_surfaces(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    """rho = sqrt(V(s) / V_edge) of the flux surface through a point, not the
    geometric distance from the axis."""
    equilibrium = _circular_equilibrium(dataset_equilibrium, 3.0, 1.0, shift=0.2)
    source = neutron_wall_load._FluxSurfaceSource(
        equilibrium, _settings().source_profile
    )
    rng = np.random.default_rng(0)
    s = rng.uniform(0.0, 1.0, 5000)
    theta = rng.uniform(0.0, 2 * np.pi, 5000)
    phi = rng.uniform(0.0, 2 * np.pi, 5000)
    r = 3.0 + 0.2 * (1 - s) + np.sqrt(s) * np.cos(theta)
    xyz = np.stack((r * np.cos(phi), r * np.sin(phi), np.sqrt(s) * np.sin(theta)), -1)
    expected = _exact_shifted_circle_rho(xyz, 3.0, 1.0, 0.2)

    rho = source.normalized_effective_radius(xyz)

    np.testing.assert_allclose(expected**2, s * (3.0 + 0.2 * (1 - s)) / 3.0)
    np.testing.assert_allclose(rho, expected, atol=2e-3)
    # The volume label differs from sqrt(s), and both from the geometric distance
    # to the axis divided by the edge distance in the same direction.
    assert np.max(np.abs(expected - np.sqrt(s))) > 1e-2
    np.testing.assert_allclose(source.edge_volume, 2 * np.pi**2 * 3.0, rtol=1e-12)


def test_normalized_effective_radius_on_vmec_flux_surfaces(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    equilibrium = dataset_equilibrium
    source = neutron_wall_load._FluxSurfaceSource(
        equilibrium, _settings().source_profile
    )
    rng = np.random.default_rng(1)
    surface = rng.integers(1, equilibrium.ns, 5000)
    theta = rng.uniform(0.0, 2 * np.pi, 5000)
    phi = rng.uniform(0.0, 2 * np.pi, 5000)
    angle = equilibrium.xm * theta[:, None] - equilibrium.xn * phi[:, None]
    r = np.sum(equilibrium.rmnc.T[surface] * np.cos(angle), axis=1)
    z = np.sum(equilibrium.zmns.T[surface] * np.sin(angle), axis=1)
    xyz = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=-1)
    volume = np.concatenate(([0.0], np.cumsum(equilibrium.vp[1:])))
    expected = np.sqrt(volume / volume[-1])[surface]

    rho = source.normalized_effective_radius(xyz)

    np.testing.assert_allclose(source.edge_volume, equilibrium.volume_p, rtol=1e-6)
    # The polar tables are interpolated in angle and phi; on this strongly shaped
    # equilibrium the largest error is a few 1e-3.
    np.testing.assert_allclose(rho, expected, atol=1e-2)
    assert np.sqrt(np.mean((rho - expected) ** 2)) < 1e-3


@pytest.mark.parametrize("major_radius", [3.0, 10.0])
def test_wall_load_integrates_to_total_power_on_a_torus(
    dataset_equilibrium: vmec_utils.VmecppWOut, major_radius: float
) -> None:
    result = neutron_wall_load.compute_neutron_wall_load(
        equilibrium=_circular_equilibrium(dataset_equilibrium, major_radius, 1.0),
        wall=_circular_torus(major_radius, 1.3),
        total_power=2.0,
        settings=_settings(n_theta_wall=16, n_phi_wall=2),
    )

    assert result.n_periods == 1
    np.testing.assert_allclose(
        result.wall_area, 4 * np.pi**2 * major_radius * 1.3, rtol=1e-6
    )
    np.testing.assert_allclose(result.mean_wall_load, 2.0 / result.wall_area)
    assert abs(result.power_balance_error) < 5e-3


def test_wall_load_on_a_torus_is_axisymmetric_and_peaks_outboard(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    result = neutron_wall_load.compute_neutron_wall_load(
        equilibrium=_circular_equilibrium(dataset_equilibrium, 3.0, 1.0),
        wall=_circular_torus(3.0, 1.3),
        settings=_settings(n_theta_wall=16, n_phi_wall=3),
    )

    load = result.wall_load
    # The direction quadrature is aligned differently at each wall point, so the
    # load is axisymmetric only to within its error.
    np.testing.assert_allclose(load, load[:, :1].repeat(3, axis=1), rtol=1e-2)
    # Up-down symmetry: theta -> -theta.
    np.testing.assert_allclose(load[1:, 0], load[:0:-1, 0], rtol=1e-2)
    # theta = 0 is the outboard midplane, theta = pi the inboard one.
    assert np.argmax(load[:, 0]) == 0
    assert np.argmin(load[:, 0]) == 8


def test_wall_load_approaches_uniform_at_large_aspect_ratio(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    """For a thin torus the wall sees a straight cylinder, on which a coaxial source
    gives a uniform load."""
    result = neutron_wall_load.compute_neutron_wall_load(
        equilibrium=_circular_equilibrium(dataset_equilibrium, 100.0, 1.0),
        wall=_circular_torus(100.0, 1.3),
        settings=_settings(n_theta_wall=8, n_phi_wall=1),
    )

    assert abs(result.power_balance_error) < 5e-3
    assert result.peaking_factor < 1.04
    assert np.min(result.wall_load) / result.mean_wall_load > 0.98


def test_wall_load_on_a_stellarator(
    test_boundary_equilibrium: tuple[
        vmec_utils.VmecppWOut, surface_rz_fourier.SurfaceRZFourier
    ],
) -> None:
    equilibrium, boundary = test_boundary_equilibrium
    result = neutron_wall_load.compute_neutron_wall_load(
        equilibrium=equilibrium,
        wall=_scaled_about_centre(boundary, 1.2),
        settings=_settings(n_theta_wall=16, n_phi_wall=8),
    )

    assert result.n_periods == equilibrium.nfp
    assert abs(result.power_balance_error) < 5e-3
    assert result.peaking_factor > 1.0
    # Stellarator symmetry: load(theta, phi) = load(-theta, -phi).
    load = result.wall_load
    mirrored = load[(-np.arange(16)) % 16][:, (-np.arange(8)) % 8]
    np.testing.assert_allclose(load, mirrored, rtol=1e-2)


def test_wall_load_is_linear_in_total_power_and_conserves_peaked_sources(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    concentric = _circular_equilibrium(dataset_equilibrium, 3.0, 1.0)
    wall = _circular_torus(3.0, 1.5)
    grid = {"n_theta_wall": 8, "n_phi_wall": 1}
    # (1 - rho^2)^2, as a power series in rho^2 and as an interpolated profile.
    peaked_profile = flux_power_series.FluxPowerSeriesProfile(
        coefficients=[1.0, -2.0, 1.0]
    )
    rho = np.linspace(0.0, 1.0, 101)
    peaked_interpolated_profile = radial_profile.InterpolatedRadialProfile(
        rho=rho, values=(1 - rho**2) ** 2
    )

    uniform = neutron_wall_load.compute_neutron_wall_load(
        concentric, wall, total_power=1.0, settings=_settings(**grid)
    )
    doubled = neutron_wall_load.compute_neutron_wall_load(
        concentric, wall, total_power=2.0, settings=_settings(**grid)
    )
    peaked = neutron_wall_load.compute_neutron_wall_load(
        concentric, wall, settings=_settings(source_profile=peaked_profile, **grid)
    )
    peaked_interpolated = neutron_wall_load.compute_neutron_wall_load(
        concentric,
        wall,
        settings=_settings(source_profile=peaked_interpolated_profile, **grid),
    )
    # The same profile on flux surfaces shifted outwards by 0.2 m on axis.
    peaked_shifted = neutron_wall_load.compute_neutron_wall_load(
        _circular_equilibrium(dataset_equilibrium, 3.0, 1.0, shift=0.2),
        wall,
        settings=_settings(source_profile=peaked_profile, **grid),
    )

    np.testing.assert_allclose(doubled.wall_load, 2 * uniform.wall_load)
    for result in (uniform, peaked, peaked_shifted):
        assert abs(result.power_balance_error) < 5e-3
    np.testing.assert_allclose(
        peaked_interpolated.wall_load, peaked.wall_load, rtol=1e-4
    )
    # A source concentrated near the centre loads the wall more evenly.
    assert peaked.peaking_factor < uniform.peaking_factor
    # Moving the source outwards with the flux surfaces raises the outboard load
    # (theta = 0) and lowers the inboard one (theta = pi).
    assert peaked_shifted.wall_load[0, 0] > 1.02 * peaked.wall_load[0, 0]
    assert peaked_shifted.wall_load[4, 0] < 0.98 * peaked.wall_load[4, 0]


def test_settings_round_trip() -> None:
    power_series = _settings(
        source_profile=flux_power_series.FluxPowerSeriesProfile(
            coefficients=[1.0, -1.0]
        ),
        n_theta_wall=8,
    )
    restored = neutron_wall_load.NeutronWallLoadSettings.model_validate_json(
        power_series.model_dump_json()
    )
    assert restored == power_series

    rho = np.linspace(0.0, 1.0, 5)
    interpolated = _settings(
        source_profile=radial_profile.InterpolatedRadialProfile(
            rho=rho, values=1 - rho**2
        )
    )
    restored = neutron_wall_load.NeutronWallLoadSettings.model_validate(
        interpolated.model_dump()
    )
    assert isinstance(restored.source_profile, radial_profile.InterpolatedRadialProfile)
    np.testing.assert_array_equal(restored.source_profile.values, 1 - rho**2)

    with pytest.raises(pydantic.ValidationError):
        _settings(n_polar_directions=0)


def test_wall_must_enclose_the_plasma(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    with pytest.raises(ValueError, match="does not enclose"):
        neutron_wall_load.compute_neutron_wall_load(
            equilibrium=_circular_equilibrium(dataset_equilibrium, 3.0, 1.0),
            wall=_circular_torus(3.0, 0.9),
        )


def test_wall_cross_sections_must_be_star_shaped(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    # A strongly indented (kidney-shaped) cross section.
    r_cos = np.array([[0.0, 3.0, 0.0], [0.0, 1.5, 0.0], [0.0, 1.35, 0.0]])
    z_sin = np.array([[0.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 0.0]])
    kidney = surface_rz_fourier.SurfaceRZFourier(r_cos=r_cos, z_sin=z_sin)

    with pytest.raises(ValueError, match="star-shaped"):
        neutron_wall_load.compute_neutron_wall_load(
            equilibrium=_circular_equilibrium(dataset_equilibrium, 3.0, 1.0),
            wall=kidney,
        )


def test_flux_surfaces_must_be_star_shaped_and_nested(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    circular = _circular_equilibrium(dataset_equilibrium, 3.0, 1.0)
    s = np.linspace(0.0, 1.0, circular.ns)
    kidney = circular.model_copy(
        update={
            "mnmax": 3,
            "xm": np.array([0, 1, 2]),
            "xn": np.array([0, 0, 0]),
            "rmnc": np.vstack((circular.rmnc, 0.9 * s)),
            "zmns": np.vstack((circular.zmns, np.zeros(circular.ns))),
        }
    )
    with pytest.raises(ValueError, match="star-shaped"):
        neutron_wall_load._FluxSurfaceSource(kidney, _settings().source_profile)

    # The surfaces cross: the outer half shrinks back towards the axis.
    radius = np.where(s < 0.5, np.sqrt(s), np.sqrt(1.0 - s) + 0.1)
    crossing = circular.model_copy(
        update={
            "rmnc": np.stack((circular.rmnc[0], radius)),
            "zmns": np.stack((circular.zmns[0], radius)),
        }
    )
    with pytest.raises(ValueError, match="nested"):
        neutron_wall_load._FluxSurfaceSource(crossing, _settings().source_profile)


def test_source_profile_must_be_non_negative(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        neutron_wall_load.compute_neutron_wall_load(
            equilibrium=_circular_equilibrium(dataset_equilibrium, 3.0, 1.0),
            wall=_circular_torus(3.0, 1.3),
            settings=_settings(
                source_profile=flux_power_series.FluxPowerSeriesProfile(
                    coefficients=[-0.5, 1.0]
                ),
                n_theta_wall=4,
                n_phi_wall=1,
            ),
        )


def test_non_stellarator_symmetric_equilibria_are_rejected(
    dataset_equilibrium: vmec_utils.VmecppWOut,
) -> None:
    equilibrium = dataset_equilibrium.model_copy(update={"lasym": True})
    with pytest.raises(NotImplementedError):
        neutron_wall_load.compute_neutron_wall_load(
            equilibrium, _circular_torus(1.0, 0.5)
        )
