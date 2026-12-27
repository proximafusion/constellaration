"""JAX path from a fixed-resolution design PyTree to equilibrium metrics."""

from typing import TYPE_CHECKING, Protocol

import jax.numpy as jnp
from vmecpp import autodiff_wout

from constellaration import forward_model
from constellaration.geometry import surface_utils
from constellaration.mhd import ideal_mhd_parameters_utils, vmec_settings, vmec_utils
from constellaration.omnigeneity import qi_distance

if TYPE_CHECKING:
    from constellaration.problems import Design


class DifferentiableForwardModel(Protocol):
    def __call__(
        self,
        design: "Design",
        qi_target_fields: list[qi_distance.DudtQIField] | None = None,
    ) -> forward_model.ConstellarationMetrics:
        ...


def make_forward_model(
    reference: "Design",
    settings: forward_model.ConstellarationSettings,
) -> DifferentiableForwardModel:
    """Freeze VMEC resolution and quadrature; return a JIT/grad-ready callable.

    Use float64 and pass designs with the same mode layout, field periods and
    pressure-profile degree as the reference. Non-converged VMEC solves raise;
    undefined metrics are not converted to artificial penalties. Boundary
    coordinates are preserved throughout optimization. Use the problem's
    `evaluate` method for scores with the benchmark's orientation convention.
    Supports the Goodman residual and fitted Dudt QI distance. When
    `qi_distance_settings` is set and no explicit targets are supplied, a host fit
    provides the Dudt distance and its envelope derivative on the last Boozer
    surface. With a supplied target, the model differentiates its distance instead.
    """
    boundary = reference.boundary
    resolution = settings.vmec_settings
    if resolution is None:
        resolution = vmec_settings.create_vmec_settings_from_preset(
            boundary, settings.vmec_preset_settings
        )
        mpol = max(resolution.n_poloidal_modes, boundary.n_poloidal_modes)
        ntor = max(resolution.max_toroidal_mode, boundary.max_toroidal_mode)
        (
            ntheta,
            nphi,
        ) = surface_utils.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(
            mpol, ntor
        )
        final = resolution.multigrid_steps[-1]
        resolution = resolution.model_copy(
            update=dict(
                n_poloidal_modes=mpol,
                max_toroidal_mode=ntor,
                n_poloidal_grid_points=max(ntheta, resolution.n_poloidal_grid_points),
                n_toroidal_grid_points=max(nphi, resolution.n_toroidal_grid_points),
                multigrid_steps=[
                    *resolution.multigrid_steps[:-1],
                    final.model_copy(
                        update={"force_tolerance": min(1e-18, final.force_tolerance)}
                    ),
                ],
            )
        )
    if (
        resolution.n_poloidal_modes < boundary.n_poloidal_modes
        or resolution.max_toroidal_mode < boundary.max_toroidal_mode
    ):
        raise ValueError("VMEC resolution would truncate design modes")
    template = vmec_utils.build_vmecpp_indata(
        ideal_mhd_parameters_utils.design_to_ideal_mhd_parameters(reference),
        boundary,
        resolution,
    )
    solve = vmec_utils.make_equilibrium_solver(
        template, verbose=resolution.verbose, max_threads=resolution.max_threads
    )
    ns = int(template.ns_array[-1])
    if ns < 5:
        raise ValueError("Differentiable metrics need at least five VMEC radial points")
    static = autodiff_wout.static_fields(template)
    template_wout = vmec_utils.VmecppWOut.model_construct(**static)
    qi_spectrum = (
        forward_model._prepare_boozer_spectrum(
            template_wout, settings.boozer_preset_settings
        )
        if settings.qi_settings is not None or settings.qi_distance_settings is not None
        else None
    )
    gamma = forward_model._prepare_gamma_c(template_wout, settings)

    def model(
        design: "Design",
        qi_target_fields: list[qi_distance.DudtQIField] | None = None,
    ) -> forward_model.ConstellarationMetrics:
        boundary = jnp.stack((design.boundary.r_cos, design.boundary.z_sin))
        pressure, flux = ideal_mhd_parameters_utils.design_pressure_and_flux(design)
        wout = solve(boundary, pressure, flux)
        equilibrium = vmec_utils.VmecppWOut.model_construct(**{**static, **wout})
        spectrum = qi_spectrum(equilibrium) if qi_spectrum is not None else None
        metrics = forward_model._metrics_from_equilibrium(
            equilibrium, settings, spectrum, gamma, qi_target_fields
        )
        if settings.qi_distance_settings is not None and qi_target_fields is None:
            if spectrum is None:
                raise ValueError("Dudt QI distance requires a Boozer preset")
            distance = qi_distance.fitted_qi_distance(
                spectrum.bmnc_b[:, -1],
                spectrum.iota[-1],
                spectrum.xm_b,
                spectrum.xn_b,
                template_wout.nfp,
                settings.qi_distance_settings,
            )
            # Keep the JAX scalar on the tape; reporting converts it to float.
            return metrics.model_copy(update={"qi_dudt": distance})
        return metrics

    return model
