from collections.abc import Callable

import jax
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
from constellaration.omnigeneity import gamma_c, qi, qi_distance
from constellaration.utils import pytree

_BENCHMARK_QI_DISTANCE_SEEDS = ((0.0, 2e-2),)
_BENCHMARK_QI_DISTANCE_PROFILE_MODES = 12
BENCHMARK_QI_DISTANCE_SETTINGS = qi_distance.QIDistanceEvaluationSettings(
    solve=qi_distance.QIDistanceSettings(
        n_alpha=16,
        n_eta=32,
        max_residual_evaluations=1000,
        jacobian_penalty="constraint",
    ),
    midpoint_modes_shape=(3, 11),
    midpoint_seeds=_BENCHMARK_QI_DISTANCE_SEEDS,
    well_modes=_BENCHMARK_QI_DISTANCE_PROFILE_MODES,
    maximum_plane="period_start",
)
"""The Dudt QI distance whose edge values were correlated with NEO's epsilon effective
on 200 dataset equilibria: 3 x 11 midpoint modes, 12 well-spline increments and the
field scale, fitted on a 16 x 32 grid with sampled Jacobian constraints. One SLSQP
fit from one seed with the maximum at the start of the field period, where
ConStellaration boundaries place it. On those 200 equilibria, this seed came within
0.1% of the best of eight seeds in 196 and within 1% in all, and only 2 fitted better
with the maximum half a period later."""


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
    qi_dudt: float | None = None
    """The Dudt QI distance, summed over the Boozer surfaces as `qi` is: to the fitted
    targets, or to the given target fields."""
    qi_target_mapping_jacobian: tuple[float, ...] | None = None
    """The given target fields' map Jacobians at the nodes the fit constrains, surface
    by surface. A target is QI only while these stay positive; the fit keeps them at
    or above `QIDistanceSettings.mapping_jacobian_margin`."""
    qi_distance_evaluations: list[qi_distance.QIDistanceEvaluation] | None = None
    """The QI distance fit on each Boozer surface: the minimizing target field, its
    convergence diagnostics and every seed run. Set whenever the QI distance is
    enabled, including where a fit that did not converge or folded withholds
    `qi_dudt`."""

    mean_nemov_gamma_c: float | None = None

    flux_compression_in_regions_of_bad_curvature: float | None = None

    def to_reporting_metrics(self) -> "ConstellarationMetrics":
        """Materialize concrete JAX values and validate the reporting model."""
        values = dict(self)
        evaluations = values.pop("qi_distance_evaluations")
        profiles = {
            name: values.pop(name)
            for name in ("normalized_mercier_profile", "qi_target_mapping_jacobian")
        }
        return ConstellarationMetrics.model_validate(
            dict(
                {
                    name: None if value is None else float(value)
                    for name, value in values.items()
                },
                **{
                    name: None if value is None else np.asarray(value).tolist()
                    for name, value in profiles.items()
                },
                qi_distance_evaluations=evaluations,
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

    magnetic_mirror_temperature: float = pydantic.Field(
        default=1e-3, ge=0, allow_inf_nan=False
    )
    """Smooth mirror extrema for optimization; zero uses sampled extrema."""

    boozer_preset_settings: boozer_module.BoozerPresetSettings | None = (
        boozer_module.BoozerPresetSettings(
            normalized_toroidal_flux=[1.0],
        )
    )
    qi_settings: qi.QISettings | None = None
    """Enable the Goodman QI residual. Requires a Boozer preset."""

    qi_distance_settings: qi_distance.QIDistanceEvaluationSettings | None = None
    """Enable the SciPy QI distance fit for reporting. Requires a Boozer preset. Its
    `solve` settings also set the residual of given target fields."""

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
        """High-fidelity benchmark settings, including the Goodman QI residual."""
        return ConstellarationSettings(
            vmec_preset_settings=vmec_settings_module.VmecPresetSettings(
                fidelity="high_fidelity",
            ),
            magnetic_mirror_temperature=0.0,
            qi_settings=qi.QISettings(),
        )

    @staticmethod
    def default_high_fidelity_skip_qi() -> "ConstellarationSettings":
        return ConstellarationSettings(
            vmec_preset_settings=vmec_settings_module.VmecPresetSettings(
                fidelity="high_fidelity",
            ),
            magnetic_mirror_temperature=0.0,
            boozer_preset_settings=None,
            qi_settings=None,
        )


def forward_model(
    boundary: surface_rz_fourier.SurfaceRZFourier,
    ideal_mhd_parameters: ideal_mhd_parameters_module.IdealMHDParameters | None = None,
    settings: ConstellarationSettings | None = None,
    qi_target_fields: list[qi_distance.DudtQIField] | None = None,
) -> ConstellarationMetrics:
    """Solve in the supplied boundary coordinates and return the metrics.

    For benchmark scores, use the problem's `evaluate` method, which also
    standardizes the boundary orientation before computing metrics.

    If you also need the equilibrium, call
    ``vmec_utils.run_vmec(boundary, mhd_parameters, vmec_settings)`` and then
    ``metrics_from_equilibrium(equilibrium, settings)``. This avoids solving twice.

    Args:
        boundary: the boundary surface of the plasma.
        ideal_mhd_parameters: the ideal-MHD parameters; if None, default parameters in
            vacuum are used.
        settings: the settings for the forward model; if None, default settings are
            used.
        qi_target_fields: QI target fields, one per Boozer surface, to measure
            `qi_dudt` against instead of fitting them; see `metrics_from_equilibrium`.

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

    return metrics_from_equilibrium(equilibrium, settings, qi_target_fields)


def metrics_from_equilibrium(
    equilibrium: vmec_utils.VmecppWOut,
    settings: ConstellarationSettings,
    qi_target_fields: list[qi_distance.DudtQIField] | None = None,
) -> ConstellarationMetrics:
    """Evaluate metrics and any requested QI fits for a solved equilibrium.

    Args:
        equilibrium: The solved equilibrium.
        settings: The metrics to evaluate.
        qi_target_fields: QI target fields, one per Boozer surface. When given,
            `qi_dudt` is the distance to these fields instead of to fitted ones,
            `qi_target_mapping_jacobian` reports their map Jacobians, and the SciPy
            fit is skipped. For optimizing the targets jointly with the boundary;
            the differentiable model takes them too.

    Returns:
        The metrics.

    Raises:
        ValueError: If target fields are given without `qi_distance_settings` and a
            Boozer preset, or not one per Boozer surface.
    """
    spectrum = None
    distance_settings = settings.qi_distance_settings
    if settings.qi_settings is not None or distance_settings is not None:
        transform = _prepare_boozer_spectrum(
            equilibrium, settings.boozer_preset_settings
        )
        if transform is not None:
            spectrum = transform(equilibrium)

    metrics = _metrics_from_equilibrium(
        equilibrium,
        settings,
        spectrum,
        _prepare_gamma_c(equilibrium, settings),
        qi_target_fields,
    ).to_reporting_metrics()
    if spectrum is None or distance_settings is None or qi_target_fields is not None:
        return metrics

    evaluations = qi_distance_evaluations(spectrum, equilibrium.nfp, distance_settings)
    metrics.qi_distance_evaluations = evaluations
    solutions = [evaluation.solution for evaluation in evaluations]
    if all(s.converged and s.orientation_preserved for s in solutions):
        metrics.qi_dudt = sum(s.distance for s in solutions)
    return metrics


def qi_distance_evaluations(
    spectrum: boozer_module.BoozerSpectrum,
    n_field_periods: int,
    settings: qi_distance.QIDistanceEvaluationSettings,
) -> list[qi_distance.QIDistanceEvaluation]:
    """Fit the Dudt QI target to each surface of the spectrum.

    Args:
        spectrum: The Boozer spectrum, with its iota on each surface.
        n_field_periods: The configuration's number of field periods.
        settings: The seeds and the solves.

    Returns:
        One evaluation per surface, minimized over the QI field's shape and extrema,
        with its convergence record.
    """
    return [
        qi_distance.evaluate_qi_distance(
            qi_distance.BoozerSurfaceSpectrum(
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
    spectrum: boozer_module.BoozerSpectrum | None,
    gamma: Callable[[vmec_utils.VmecppWOut], jax.Array] | None,
    qi_target_fields: list[qi_distance.DudtQIField] | None = None,
) -> ConstellarationMetrics:
    """Shared metric evaluation for concrete and traced VMEC outputs."""
    (
        n_poloidal_points,
        n_toroidal_points,
    ) = surface_utils.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(
        n_poloidal_modes=equilibrium.mpol,
        max_toroidal_mode=equilibrium.ntor,
    )
    nfp = equilibrium.nfp
    axis_iota, edge_iota = equilibrium.iotaf[0], equilibrium.iotaf[-1]
    mirror = magnetics_utils.magnetic_mirror_ratio(
        equilibrium, temperature=settings.magnetic_mirror_temperature
    ).values

    # Use one periodic field period without duplicating either endpoint.
    # Keep half the legacy grid spacing in both directions.
    theta_phi = surface_utils.make_theta_phi_grid(
        n_theta=2 * (n_poloidal_points - 1),
        n_phi=4 * (n_toroidal_points - 1),
        phi_upper_bound=2 * np.pi / nfp,
    )
    # In a QI/QP configuration, the magnetic gradient scale length should scale
    # proportionally to (a A) / n_field_periods,
    # where a is the minor radius and A is the aspect ratio.
    # We normalize by the number of field periods to make the metric independent of
    # the configuration number of field periods.
    edge_gradient_length = (
        magnetics_utils.minimum_normalized_magnetic_gradient_scale_length(
            equilibrium, theta_phi
        )
        * nfp
    )

    goodman_qi = None
    if settings.qi_settings is not None and spectrum is not None:
        goodman_qi = qi.quasi_isodynamicity_residual(
            spectrum,
            nfp,
            settings.qi_settings,
            equilibrium.bmnc[1, 1] if equilibrium.ntor else 0.0,
        )

    target_distance = target_jacobian = None
    if qi_target_fields is not None:
        if spectrum is None or settings.qi_distance_settings is None:
            raise ValueError(
                "QI target fields need qi_distance_settings and a Boozer preset."
            )
        if len(qi_target_fields) != spectrum.bmnc_b.shape[1]:
            raise ValueError("Pass one QI target field per Boozer surface.")
        distances = [
            qi_distance.target_field_distance(
                spectrum.bmnc_b[:, surface],
                spectrum.iota[surface],
                field=field,
                xm_b=spectrum.xm_b,
                xn_b=spectrum.xn_b,
                settings=settings.qi_distance_settings.solve,
            )
            for surface, field in enumerate(qi_target_fields)
        ]
        target_distance = sum(d.distance for d in distances)
        target_jacobian = jnp.concatenate(
            [d.mapping_jacobian.ravel() for d in distances]
        )

    flux_compression = None
    if settings.turbulent_settings is not None:
        flux_compression = (
            turbulent_transport.compute_flux_compression_in_regions_of_bad_curvature(
                equilibrium, settings.turbulent_settings
            )
        )

    return ConstellarationMetrics.model_construct(
        normalized_mercier_profile=magnetics_utils.normalized_mercier_profile(
            equilibrium
        ),
        volume_averaged_beta=equilibrium.betatotal,
        beta_peaking_factor=magnetics_utils.beta_peaking_factor(equilibrium),
        aspect_ratio=equilibrium.aspect,
        aspect_ratio_over_edge_rotational_transform=equilibrium.aspect / edge_iota,
        max_elongation=geometry_utils.max_elongation(
            equilibrium, n_poloidal_points, n_toroidal_points
        ),
        edge_rotational_transform_over_n_field_periods=edge_iota / nfp,
        axis_rotational_transform_over_n_field_periods=axis_iota / nfp,
        average_triangularity=geometry_utils.equilibrium_average_triangularity(
            equilibrium
        ),
        vacuum_well=magnetics_utils.vacuum_well(equilibrium),
        axis_magnetic_mirror_ratio=mirror[0],
        edge_magnetic_mirror_ratio=mirror[-1],
        minimum_normalized_magnetic_gradient_scale_length=edge_gradient_length,
        qi=goodman_qi,
        qi_dudt=target_distance,
        qi_target_mapping_jacobian=target_jacobian,
        mean_nemov_gamma_c=None if gamma is None else jnp.mean(gamma(equilibrium)),
        flux_compression_in_regions_of_bad_curvature=flux_compression,
    )


def _prepare_boozer_spectrum(
    equilibrium: vmec_utils.VmecppWOut,
    preset: boozer_module.BoozerPresetSettings | None,
) -> Callable[[vmec_utils.VmecppWOut], boozer_module.BoozerSpectrum] | None:
    """Prepare a reusable transform for the QI surfaces at this VMEC resolution."""
    if preset is None:
        return None
    transform = boozer_module.make_transform(
        {key: getattr(equilibrium, key) for key in ("xm", "xn", "xm_nyq", "xn_nyq")},
        nfp=equilibrium.nfp,
        ns=equilibrium.ns,
        mboz=max(6 * equilibrium.mpol, 2),
        nboz=max(2 * equilibrium.ntor - 1, 0),
        surfaces=preset.normalized_toroidal_flux,
        magnetic_only=True,
    )

    def spectrum(wout: vmec_utils.VmecppWOut) -> boozer_module.BoozerSpectrum:
        fields = {
            key: getattr(wout, key)
            for key in ("iotas", "rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc")
        }
        return transform(fields)[0]

    return spectrum


def _prepare_gamma_c(
    equilibrium: vmec_utils.VmecppWOut, settings: ConstellarationSettings
) -> Callable[[vmec_utils.VmecppWOut], jax.Array] | None:
    if settings.gamma_c_settings is None:
        return None
    return gamma_c.make_gamma_c(equilibrium, settings.gamma_c_settings)[1]
