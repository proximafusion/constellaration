import jax.numpy as jnp
import numpy as np
import pydantic

from constellaration.boozer import boozer as boozer_module
from constellaration.geometry import surface_rz_fourier, surface_utils
from constellaration.mhd import geometry_utils
from constellaration.mhd import ideal_mhd_parameters as ideal_mhd_parameters_module
from constellaration.mhd import magnetics_utils, turbulent_transport
from constellaration.mhd import vmec_settings as vmec_settings_module
from constellaration.mhd import vmec_utils
from constellaration.omnigeneity import gamma_c, landreman_qi, qi
from constellaration.utils import pytree


@pytree.register_pydantic_data
class ConstellarationMetrics(pydantic.BaseModel):
    aspect_ratio: float

    aspect_ratio_over_edge_rotational_transform: float

    max_elongation: float

    axis_rotational_transform_over_n_field_periods: float

    edge_rotational_transform_over_n_field_periods: float

    axis_magnetic_mirror_ratio: float

    edge_magnetic_mirror_ratio: float

    average_triangularity: float

    vacuum_well: float

    minimum_normalized_magnetic_gradient_scale_length: float
    """Normalized edge gradient-length minimum estimated with Newton refinement."""

    normalized_mercier_profile: tuple[float, ...] | None = None
    """Normalized Mercier values at every interior VMEC full-grid sample."""

    volume_averaged_beta: float | None = None
    beta_peaking_factor: float | None = None

    qi: float | None = None
    qi_landreman: float | None = None
    """The Landreman QI distance, summed over the Boozer surfaces as `qi` is."""

    mean_nemov_gamma_c: float | None = None

    flux_compression_in_regions_of_bad_curvature: float | None = None

    def to_reporting_metrics(self) -> "ConstellarationMetrics":
        """Materialize concrete JAX values and validate the reporting model."""
        values = dict(self)
        profile = values.pop("normalized_mercier_profile")
        return ConstellarationMetrics.model_validate(
            dict(
                {
                    name: None if value is None else float(value)
                    for name, value in values.items()
                },
                normalized_mercier_profile=None
                if profile is None
                else np.asarray(profile).tolist(),
            )
        )


class ConstellarationSettings(pydantic.BaseModel):
    vmec_preset_settings: vmec_settings_module.VmecPresetSettings = (
        vmec_settings_module.VmecPresetSettings(
            fidelity="low_fidelity",
        )
    )
    vmec_settings: vmec_settings_module.VmecSettings | None = None
    """Explicit resolution override; when set, the VMEC preset is ignored."""

    boozer_preset_settings: boozer_module.BoozerPresetSettings | None = (
        boozer_module.BoozerPresetSettings(
            normalized_toroidal_flux=[1.0],
        )
    )
    qi_settings: qi.QISettings | None = qi.QISettings()
    landreman_qi_settings: landreman_qi.LandremanQIEvaluationSettings | None = None
    """Off by default. A scipy solve per surface, so only `metrics_from_equilibrium`
    evaluates it, outside any JAX transformation; it needs `qi_settings`, whose Boozer
    spectrum it shares."""

    gamma_c_settings: gamma_c.GammaCSettings | None = None
    turbulent_settings: (
        turbulent_transport.IdealMHDTurbulentTransportMetricsSettings | None
    ) = turbulent_transport.IdealMHDTurbulentTransportMetricsSettings(
        normalized_toroidal_flux=np.array([0.7**2]),
        n_field_lines=101,
        n_toroidal_points=64,
    )

    @staticmethod
    def default_high_fidelity() -> "ConstellarationSettings":
        return ConstellarationSettings(
            vmec_preset_settings=vmec_settings_module.VmecPresetSettings(
                fidelity="high_fidelity",
            ),
        )

    @staticmethod
    def default_high_fidelity_skip_qi() -> "ConstellarationSettings":
        return ConstellarationSettings(
            vmec_preset_settings=vmec_settings_module.VmecPresetSettings(
                fidelity="high_fidelity",
            ),
            boozer_preset_settings=None,
            qi_settings=None,
        )


def forward_model(
    boundary: surface_rz_fourier.SurfaceRZFourier,
    ideal_mhd_parameters: ideal_mhd_parameters_module.IdealMHDParameters | None = None,
    settings: ConstellarationSettings | None = None,
) -> ConstellarationMetrics:
    """Runs the forward model.

    Args:
        boundary: the boundary surface of the plasma.
        ideal_mhd_parameters: the ideal-MHD parameters; if None, default parameters in
            vacuum are used.
        settings: the settings for the forward model; if None, default settings are
            used.

    Returns:
        The computed metrics for the boundary.
    """
    if ideal_mhd_parameters is None:
        ideal_mhd_parameters = (
            ideal_mhd_parameters_module.boundary_to_ideal_mhd_parameters(boundary)
        )
    if settings is None:
        settings = ConstellarationSettings()
    vmec_settings = settings.vmec_settings or (
        vmec_settings_module.create_vmec_settings_from_preset(
            boundary,
            settings=settings.vmec_preset_settings,
        )
    )
    equilibrium = vmec_utils.run_vmec(
        boundary=boundary,
        mhd_parameters=ideal_mhd_parameters,
        vmec_settings=vmec_settings,
    )

    return metrics_from_equilibrium(equilibrium, settings)


def metrics_from_equilibrium(
    equilibrium: vmec_utils.VmecppWOut,
    settings: ConstellarationSettings,
) -> ConstellarationMetrics:
    """Evaluate reporting metrics for an already solved equilibrium."""
    transform = _prepare_boozer_transform(equilibrium, settings)
    gamma = _prepare_gamma_c(equilibrium, settings)
    metrics = _metrics_from_equilibrium(
        equilibrium, settings, transform, gamma
    ).to_reporting_metrics()
    if settings.landreman_qi_settings is None or transform is None:
        return metrics
    spectrum, _ = transform(_boozer_fields(equilibrium))
    evaluations = landreman_qi_evaluations(
        spectrum, equilibrium.nfp, settings.landreman_qi_settings
    )
    if any(
        not (
            evaluation.solution.converged and evaluation.solution.orientation_preserved
        )
        for evaluation in evaluations
    ):
        return metrics
    return metrics.model_copy(
        update={
            "qi_landreman": sum(
                evaluation.solution.distance for evaluation in evaluations
            )
        }
    )


def qi_spectrum(
    equilibrium: vmec_utils.VmecppWOut, settings: ConstellarationSettings
) -> boozer_module.BoozerSpectrum | None:
    """The Boozer spectrum the QI metrics are taken of, `None` where QI is off."""
    transform = _prepare_boozer_transform(equilibrium, settings)
    return None if transform is None else transform(_boozer_fields(equilibrium))[0]


def landreman_qi_evaluations(
    spectrum: boozer_module.BoozerSpectrum,
    n_field_periods: int,
    settings: landreman_qi.LandremanQIEvaluationSettings,
) -> list[landreman_qi.LandremanQIEvaluation]:
    """The Landreman QI evaluation of each surface of the spectrum.

    Args:
        spectrum: The Boozer spectrum, with its iota on each surface.
        n_field_periods: The configuration's number of field periods.
        settings: The seeds and the solves.

    Returns:
        One evaluation per surface, minimized over the QI field's shape and extrema,
        with its convergence record.
    """
    return [
        landreman_qi.evaluate_landreman_qi_distance(
            landreman_qi.BoozerSurfaceSpectrum(
                xm_b=np.asarray(spectrum.xm_b),
                xn_b=np.asarray(spectrum.xn_b),
                bmnc_b=np.asarray(spectrum.bmnc_b[:, surface]),
                iota=float(spectrum.iota[surface]),
            ),
            n_field_periods,
            settings,
        )
        for surface in range(spectrum.bmnc_b.shape[1])
    ]


def _metrics_from_equilibrium(
    equilibrium: vmec_utils.VmecppWOut,
    settings: ConstellarationSettings,
    transform,
    gamma,
) -> ConstellarationMetrics:
    """Shared metric evaluation for concrete and traced VMEC outputs."""
    # Geometrical metrics
    (
        n_poloidal_points,
        n_toroidal_points,
    ) = surface_utils.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(
        n_poloidal_modes=equilibrium.mpol,
        max_toroidal_mode=equilibrium.ntor,
    )

    max_elongation = geometry_utils.max_elongation(
        equilibrium=equilibrium,
        n_poloidal_points=n_poloidal_points,
        n_toroidal_points=n_toroidal_points,
    )

    average_triangularity = geometry_utils.equilibrium_average_triangularity(
        equilibrium
    )

    # Magnetic metrics
    axis_rotational_transform = equilibrium.iotaf[0]
    edge_rotational_transform = equilibrium.iotaf[-1]
    vacuum_well = magnetics_utils.vacuum_well(equilibrium)
    mirror = magnetics_utils.magnetic_mirror_ratio(equilibrium).values
    axis_magnetic_mirror_ratio, edge_magnetic_mirror_ratio = mirror[0], mirror[-1]

    # Use one periodic field period without duplicating either endpoint.
    # Keep half the legacy grid spacing in both directions.
    theta_phi = surface_utils.make_theta_phi_grid(
        n_theta=2 * (n_poloidal_points - 1),
        n_phi=4 * (n_toroidal_points - 1),
        phi_upper_bound=2 * np.pi / equilibrium.n_field_periods,
    )
    # In a QI/QP configuration, the magnetic gradient scale length should scale
    # proportionally to (a A) / n_field_periods,
    # where a is the minor radius and A is the aspect ratio.
    # We normalize by the number of field periods to make the metric independent of
    # the configuration number of field periods.
    minimum_normalized_magnetic_gradient_scale_length = (
        magnetics_utils.minimum_normalized_magnetic_gradient_scale_length(
            equilibrium, theta_phi
        )
        * equilibrium.n_field_periods
    )

    # QI only needs the magnetic spectrum on the selected half-grid surfaces.
    qi_residuals = None
    if transform is not None:
        assert settings.qi_settings is not None
        spectrum, _ = transform(_boozer_fields(equilibrium))
        qi_residuals = qi.quasi_isodynamicity_residual(
            spectrum,
            equilibrium.nfp,
            settings.qi_settings,
            equilibrium.bmnc[1, 1] if equilibrium.ntor else 0.0,
        )

    if settings.turbulent_settings is not None:
        flux_compression_in_regions_of_bad_curvature = (
            turbulent_transport.compute_flux_compression_in_regions_of_bad_curvature(
                equilibrium=equilibrium,
                settings=settings.turbulent_settings,
            )
        )
    else:
        flux_compression_in_regions_of_bad_curvature = None

    metrics = ConstellarationMetrics.model_construct(
        normalized_mercier_profile=magnetics_utils.normalized_mercier_profile(
            equilibrium
        ),
        volume_averaged_beta=equilibrium.betatotal,
        beta_peaking_factor=magnetics_utils.beta_peaking_factor(equilibrium),
        aspect_ratio=equilibrium.aspect,
        aspect_ratio_over_edge_rotational_transform=equilibrium.aspect
        / edge_rotational_transform,
        max_elongation=max_elongation,
        edge_rotational_transform_over_n_field_periods=edge_rotational_transform
        / equilibrium.n_field_periods,
        axis_rotational_transform_over_n_field_periods=axis_rotational_transform
        / equilibrium.n_field_periods,
        average_triangularity=average_triangularity,
        vacuum_well=vacuum_well,
        axis_magnetic_mirror_ratio=axis_magnetic_mirror_ratio,
        edge_magnetic_mirror_ratio=edge_magnetic_mirror_ratio,
        minimum_normalized_magnetic_gradient_scale_length=minimum_normalized_magnetic_gradient_scale_length,
        qi=qi_residuals,
        mean_nemov_gamma_c=None if gamma is None else jnp.mean(gamma(equilibrium)),
        flux_compression_in_regions_of_bad_curvature=flux_compression_in_regions_of_bad_curvature,
    )

    return metrics


def _prepare_boozer_transform(
    equilibrium: vmec_utils.VmecppWOut, settings: ConstellarationSettings
):
    preset = settings.boozer_preset_settings
    if preset is None or settings.qi_settings is None:
        return None
    return boozer_module.make_transform(
        {key: getattr(equilibrium, key) for key in ("xm", "xn", "xm_nyq", "xn_nyq")},
        nfp=equilibrium.nfp,
        ns=equilibrium.ns,
        mboz=max(6 * equilibrium.mpol, 2),
        nboz=max(2 * equilibrium.ntor - 1, 0),
        surfaces=preset.normalized_toroidal_flux,
        magnetic_only=True,
    )


def _prepare_gamma_c(equilibrium, settings):
    if settings.gamma_c_settings is None:
        return None
    return gamma_c.make_gamma_c(equilibrium, settings.gamma_c_settings)[1]


def _boozer_fields(equilibrium):
    return {
        key: getattr(equilibrium, key)
        for key in ("iotas", "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc")
    }
