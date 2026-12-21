"""Uncollided neutron wall load on a first wall that encloses a plasma equilibrium.

The neutron wall load is the power per unit area carried by uncollided fusion neutrons
through a wall surrounding the plasma. Its peak value, and the peak-to-mean ratio
(peaking factor), set the local damage and heating rate of the first wall and
blanket, so they are basic inputs to first wall and blanket engineering.

The model makes the usual assumptions of a first estimate:

- Neutrons are emitted isotropically from a volumetric source S inside the last closed
  flux surface of an MHD equilibrium and travel in straight lines (no scattering, no
  attenuation).
- The source density is a function of the flux surface only,
  S = S(rho), with rho = sqrt(V(s) / V_edge) the normalized effective radius defined
  by the volume V(s) enclosed by the flux surface with normalized toroidal flux s.
- Each neutron is deposited where its straight path first leaves the wall surface.
  A source point therefore loads a wall point only if the segment between them stays
  inside the wall; paths that would cross the central hole of the torus, or a concave
  part of the wall, are occluded.

With these assumptions the load at a wall point x with outward unit normal n is

    q(x) = 1 / (4 pi) * integral over directions u with u . n < 0 of
           |u . n| * integral_0^L(u) S(x + s u) ds

where L(u) is the distance from x along u to the first point where the ray leaves
the wall. Unlike the equivalent volume integral of
S(r) (x - r) . n / (4 pi |x - r|^3), this form has no singularity, so it does not
need a source grid that is finer than the gap between the plasma and the wall.
Because every neutron leaves the wall exactly once, the wall integral of q equals the
total power. The returned `power_balance_error` measures how well the
discretisation satisfies this identity. It is a necessary check, not a sufficient one:
errors of the direction quadrature partly cancel in the wall integral, so local values
should be checked by refining the settings (see `NeutronWallLoadSettings`).

The source density at a point is found by mapping the point to flux coordinates.
In each plane of constant cylindrical angle phi (the VMEC toroidal angle), the flux
surfaces of the equilibrium are tabulated in polar coordinates about the magnetic
axis; this requires every flux surface to be star-shaped about the axis, and the
surfaces to be nested, which is checked. A point at polar angle alpha and distance r
from the axis lies between the two flux surfaces whose distances in the direction
alpha bracket r, and rho is interpolated linearly in r between them.
"""

import math
from collections.abc import Callable

import jaxtyping as jt
import numpy as np
import pydantic
from vmecpp import _pydantic_numpy as pydantic_numpy

from constellaration.geometry import radial_profile, surface_rz_fourier, surface_utils
from constellaration.mhd import flux_power_series, vmec_utils

SourceProfile = (
    flux_power_series.FluxPowerSeriesProfile | radial_profile.InterpolatedRadialProfile
)


class NeutronWallLoadSettings(pydantic.BaseModel):
    """Source profile and numerical resolution of `compute_neutron_wall_load`.

    For a resolution study on one stellarator geometry, see
    `notebooks/neutron_wall_load_convergence.py`.
    """

    source_profile: SourceProfile = flux_power_series.FluxPowerSeriesProfile(
        coefficients=[1.0]
    )
    """Relative neutron source density as a function of the normalized effective
    radius rho = sqrt(V(s) / V_edge). It is evaluated with the
    `evaluate_at_normalized_effective_radius` function of its module: a
    `FluxPowerSeriesProfile` with coefficients a_n gives sum_n a_n rho^(2 n), e.g.
    [1, -2, 1] for (1 - rho^2)^2; an `InterpolatedRadialProfile` interpolates its
    `values` on its `rho` grid. Only its shape matters: the source is scaled to emit
    `total_power`. The default is a uniform source. For a DT plasma, the fusion power
    density is roughly proportional to the square of the plasma pressure."""

    n_theta_wall: pydantic.PositiveInt = 32
    """Number of poloidal points at which the wall load is evaluated."""

    n_phi_wall: pydantic.PositiveInt = 32
    """Number of toroidal points, over one period of the load, at which the wall load
    is evaluated."""

    n_polar_directions: pydantic.PositiveInt = 16
    """Number of Gauss-Legendre points in the cosine of the angle between a ray and
    the wall normal."""

    n_azimuthal_directions: pydantic.PositiveInt = 64
    """Number of azimuthal directions of the rays around the wall normal."""

    n_steps_per_minor_radius: pydantic.PositiveInt = 40
    """Number of integration steps along each ray per minor radius of the
    equilibrium (VMEC's `Aminor_p`)."""


class NeutronWallLoad(pydantic_numpy.BaseModelWithNumpy):
    """The neutron wall load on a wall surface, over one period of the load."""

    theta_phi: jt.Float[np.ndarray, "n_theta n_phi 2"]
    """The (theta, phi) coordinates of the wall at which the load is evaluated. Phi
    covers one period of the load, [0, 2 pi / n_periods)."""

    wall_load: jt.Float[np.ndarray, "n_theta n_phi"]
    """The wall load at `theta_phi`, in units of `total_power` per square meter (W/m^2
    if the power is given in W and the surfaces in meters)."""

    n_periods: int
    """Number of toroidal periods of the load, the greatest common divisor of the
    numbers of field periods of the equilibrium and the wall."""

    wall_area: pydantic.NonNegativeFloat
    """Area of the whole wall, in square meters."""

    mean_wall_load: pydantic.NonNegativeFloat
    """Total power divided by the wall area."""

    peak_wall_load: pydantic.NonNegativeFloat
    """Maximum of the wall load over the evaluation grid."""

    peaking_factor: pydantic.NonNegativeFloat
    """Peak wall load divided by the mean wall load."""

    power_balance_error: float
    """(integral of the wall load over the wall - total power) / total power. It is
    zero for the exact solution. Local errors can be larger, see the module
    docstring."""


def compute_neutron_wall_load(
    equilibrium: vmec_utils.VmecppWOut,
    wall: surface_rz_fourier.SurfaceRZFourier,
    total_power: float = 1.0,
    settings: NeutronWallLoadSettings | None = None,
) -> NeutronWallLoad:
    """Compute the uncollided neutron wall load on a wall that encloses the plasma.

    The source density inside the last closed flux surface of `equilibrium` is
    proportional to `settings.source_profile(rho)`, where
    rho = sqrt(V(s) / V_edge) is the normalized effective radius defined by the
    volume V(s) enclosed by the flux surface with normalized toroidal flux s, taken
    from the equilibrium (`vp`, the radial derivative of the volume).

    The flux surfaces of the equilibrium must be nested and star-shaped about the
    magnetic axis in every plane of constant toroidal angle, the cross sections of
    the wall must be star-shaped about their centres (the m = 0 part of the wall),
    and the wall must enclose the last closed flux surface; all are checked.

    Args:
        equilibrium: A stellarator-symmetric VMEC equilibrium that contains the
            neutron source.
        wall: The wall surface, e.g. the first wall.
        total_power: The total neutron power emitted by the source, e.g. 80 % of the
            DT fusion power. The load is returned in units of this power per m^2.
        settings: Source profile and numerical resolution. Defaults to
            `NeutronWallLoadSettings()`.

    Returns:
        The wall load over one period of the load, with summary values.
    """
    if settings is None:
        settings = NeutronWallLoadSettings()
    if total_power <= 0.0:
        raise ValueError("total_power must be positive.")

    source = _FluxSurfaceSource(equilibrium, settings.source_profile)
    wall_sections = _StarShapedSections(wall, "wall")
    if np.any(wall_sections.normalized_radius(source.boundary_xyz) >= 1.0):
        raise ValueError("The wall does not enclose the last closed flux surface.")

    # Normalize the source density so that it emits total_power.
    source_scale = total_power / source.integrated_profile

    n_periods = math.gcd(equilibrium.nfp, wall.n_field_periods)
    n_theta_wall = settings.n_theta_wall
    n_phi_wall = settings.n_phi_wall
    theta_phi = surface_utils.make_theta_phi_grid(
        n_theta_wall, n_phi_wall, phi_upper_bound=2 * np.pi / n_periods
    )
    wall_xyz = surface_rz_fourier.evaluate_points_xyz(wall, theta_phi)
    wall_normal = np.asarray(surface_rz_fourier.evaluate_normal(wall, theta_phi))
    normal_norm = np.linalg.norm(wall_normal, axis=-1)
    # Orient the normal outwards: the enclosed volume, (1/3) * integral of x . n dA,
    # must be positive.
    if np.sum(wall_xyz * wall_normal) < 0.0:
        wall_normal = -wall_normal
    wall_unit_normal = wall_normal / normal_norm[..., np.newaxis]
    area_element = (
        normal_norm * (2 * np.pi / n_theta_wall) * (2 * np.pi / n_periods / n_phi_wall)
    )
    wall_area = float(np.sum(area_element) * n_periods)

    step = float(equilibrium.Aminor_p) / settings.n_steps_per_minor_radius
    # No ray can stay inside the wall for longer than the wall's diameter.
    max_length = 2.0 * float(np.max(np.linalg.norm(wall_xyz, axis=-1)))
    directions, direction_weights = _inward_hemisphere_quadrature(
        settings.n_polar_directions, settings.n_azimuthal_directions
    )

    wall_load = _integrate_along_rays(
        origins=wall_xyz.reshape(-1, 3),
        unit_normals=wall_unit_normal.reshape(-1, 3),
        directions=directions,
        direction_weights=direction_weights,
        source_density=source.density,
        wall_normalized_radius=wall_sections.normalized_radius,
        step=step,
        n_steps=int(np.ceil(max_length / step)),
    ).reshape(n_theta_wall, n_phi_wall) * (source_scale / (4 * np.pi))

    integrated_load = float(np.sum(wall_load * area_element) * n_periods)
    mean_wall_load = total_power / wall_area
    peak_wall_load = float(np.max(wall_load))
    return NeutronWallLoad(
        theta_phi=theta_phi,
        wall_load=wall_load,
        n_periods=n_periods,
        wall_area=wall_area,
        mean_wall_load=mean_wall_load,
        peak_wall_load=peak_wall_load,
        peaking_factor=peak_wall_load / mean_wall_load,
        power_balance_error=(integrated_load - total_power) / total_power,
    )


def _evaluate_source_profile(
    profile: SourceProfile, rho: jt.Float[np.ndarray, " n_points"]
) -> jt.Float[np.ndarray, " n_points"]:
    if isinstance(profile, flux_power_series.FluxPowerSeriesProfile):
        values = flux_power_series.evaluate_at_normalized_effective_radius(profile, rho)
    else:
        values = radial_profile.evaluate_at_normalized_effective_radius(profile, rho)
    return np.broadcast_to(np.asarray(values, dtype=float), rho.shape)


class _FluxSurfaceSource:
    """The neutron source density of an equilibrium as a function of position.

    In each of `n_phi_per_period` planes of constant phi over one field period, the
    distance of every flux surface from the magnetic axis is tabulated at
    `n_polar_angle` polar angles. The normalized effective radius rho of a point is
    then interpolated between the two flux surfaces that bracket it; it is stored on
    `n_radial` points, uniform in the distance from the axis divided by the distance
    of the last closed flux surface, and interpolated linearly in that ratio, the
    polar angle and phi.
    """

    def __init__(
        self,
        equilibrium: vmec_utils.VmecppWOut,
        source_profile: SourceProfile,
        n_theta: int = 512,
        n_phi_per_period: int = 512,
        n_polar_angle: int = 512,
        n_radial: int = 33,
        n_profile: int = 4097,
    ):
        if equilibrium.lasym:
            raise NotImplementedError(
                "Non-stellarator symmetric equilibria are not supported."
            )
        ns = int(equilibrium.ns)
        xm = np.asarray(equilibrium.xm, dtype=float)
        xn = np.asarray(equilibrium.xn, dtype=float)
        rmnc = np.asarray(equilibrium.rmnc)  # (mnmax, ns)
        zmns = np.asarray(equilibrium.zmns)

        # Enclosed volume on the full radial grid, from VMEC's dV/ds / (4 pi^2) on
        # the half grid. Only the normalized volume is used.
        vp = np.asarray(equilibrium.vp, dtype=float)
        volume = np.concatenate(([0.0], np.cumsum(vp[1:]))) / (ns - 1)
        if not np.all(np.diff(volume) > 0.0):
            raise ValueError("The enclosed volume of the equilibrium is not monotonic.")
        rho_surfaces = np.sqrt(volume / volume[-1])
        self.edge_volume = float(4 * np.pi**2 * volume[-1])

        self._period = 2 * np.pi / equilibrium.nfp
        self._n_phi = n_phi_per_period
        self._n_angle = n_polar_angle
        self._n_radial = n_radial
        phi = self._period * np.arange(n_phi_per_period) / n_phi_per_period
        theta = 2 * np.pi * np.arange(n_theta) / n_theta
        polar_angle = 2 * np.pi * np.arange(n_polar_angle) / n_polar_angle - np.pi
        normalized_distance = np.linspace(0.0, 1.0, n_radial)

        self._axis = np.empty((n_phi_per_period, 2))
        self._edge_distance = np.empty((n_polar_angle, n_phi_per_period))
        self._rho = np.empty(
            (n_radial, n_polar_angle, n_phi_per_period), dtype=np.float32
        )
        boundary_rz = np.empty((n_theta, n_phi_per_period, 2))
        orientation = 0.0
        for j, phi_j in enumerate(phi):
            # VMEC convention: R = sum rmnc cos(m theta - n phi), Z likewise with sin.
            angle = xm[np.newaxis, :] * theta[:, np.newaxis] - xn * phi_j
            cos_angle, sin_angle = np.cos(angle), np.sin(angle)
            r = (cos_angle @ rmnc).T  # (ns, n_theta)
            z = (sin_angle @ zmns).T
            dr_dtheta = -((sin_angle * xm) @ rmnc).T
            dz_dtheta = ((cos_angle * xm) @ zmns).T
            axis = np.array([np.mean(r[0]), np.mean(z[0])])
            delta_r, delta_z = r[1:] - axis[0], z[1:] - axis[1]
            cross = delta_r * dz_dtheta[1:] - delta_z * dr_dtheta[1:]
            if orientation == 0.0:
                orientation = np.sign(cross[-1, 0])
            if not np.all(cross * orientation > 0.0):
                raise ValueError(
                    "The flux surfaces of the equilibrium are not star-shaped about "
                    "the magnetic axis, which this model requires."
                )
            # Distance of each surface from the axis as a function of polar angle.
            surface_angle = np.arctan2(delta_z, delta_r)
            surface_distance = np.hypot(delta_r, delta_z)
            distance = np.zeros((ns, n_polar_angle))
            for k in range(ns - 1):
                order = np.argsort(surface_angle[k])
                distance[k + 1] = np.interp(
                    polar_angle,
                    surface_angle[k, order],
                    surface_distance[k, order],
                    period=2 * np.pi,
                )
            if not np.all(np.diff(distance, axis=0) > 0.0):
                raise ValueError(
                    "The flux surfaces of the equilibrium are not nested about the "
                    "magnetic axis, which this model requires."
                )
            self._axis[j] = axis
            self._edge_distance[:, j] = distance[-1]
            # rho at each normalized distance, by linear interpolation between the
            # two surfaces that bracket it (np.interp along each polar angle).
            ratio = distance / distance[-1]  # (ns, n_polar_angle)
            upper = np.sum(
                ratio[:, :, np.newaxis] < normalized_distance[np.newaxis, np.newaxis],
                axis=0,
            ).clip(
                1, ns - 1
            )  # (n_polar_angle, n_radial)
            columns = np.arange(n_polar_angle)[:, np.newaxis]
            ratio_0, ratio_1 = ratio[upper - 1, columns], ratio[upper, columns]
            t = (normalized_distance[np.newaxis] - ratio_0) / (ratio_1 - ratio_0)
            self._rho[:, :, j] = (
                (1 - t) * rho_surfaces[upper - 1] + t * rho_surfaces[upper]
            ).T
            boundary_rz[:, j, 0] = r[-1]
            boundary_rz[:, j, 1] = z[-1]

        phi_grid = np.broadcast_to(phi, (n_theta, n_phi_per_period))
        self.boundary_xyz = np.stack(
            (
                boundary_rz[..., 0] * np.cos(phi_grid),
                boundary_rz[..., 0] * np.sin(phi_grid),
                boundary_rz[..., 1],
            ),
            axis=-1,
        )

        # The profile is tabulated finely and interpolated linearly, which is fast
        # and keeps a non-negative table non-negative.
        self._profile_rho = np.linspace(0.0, 1.0, n_profile)
        self._profile = _evaluate_source_profile(source_profile, self._profile_rho)
        if not np.all(np.isfinite(self._profile)) or np.any(self._profile < 0.0):
            raise ValueError("source_profile must be non-negative for rho in [0, 1].")
        # integral of S dV = V_edge * integral_0^1 S(rho) 2 rho d rho, since
        # V = V_edge rho^2.
        x, w = np.polynomial.legendre.leggauss(128)
        rho_quadrature = 0.5 * (x + 1.0)
        self.integrated_profile = self.edge_volume * float(
            np.sum(
                0.5
                * w
                * 2
                * rho_quadrature
                * np.interp(rho_quadrature, self._profile_rho, self._profile)
            )
        )
        if self.integrated_profile <= 0.0:
            raise ValueError("source_profile must be positive somewhere in [0, 1].")

    def normalized_effective_radius(
        self, xyz: jt.Float[np.ndarray, "*dims 3"]
    ) -> jt.Float[np.ndarray, "*dims"]:
        """rho = sqrt(V(s) / V_edge) of the flux surface through each point; values
        >= 1 mark points outside the last closed flux surface (rho is not defined
        there and is returned as distance / distance of the last closed flux
        surface)."""
        phi_index = (
            np.mod(np.arctan2(xyz[..., 1], xyz[..., 0]), self._period)
            / self._period
            * self._n_phi
        )
        j0 = np.floor(phi_index).astype(int)
        tj = phi_index - j0
        j0 %= self._n_phi
        j1 = (j0 + 1) % self._n_phi
        axis_r = (1 - tj) * self._axis[j0, 0] + tj * self._axis[j1, 0]
        axis_z = (1 - tj) * self._axis[j0, 1] + tj * self._axis[j1, 1]
        delta_r = np.hypot(xyz[..., 0], xyz[..., 1]) - axis_r
        delta_z = xyz[..., 2] - axis_z
        angle_index = (
            (np.arctan2(delta_z, delta_r) + np.pi) / (2 * np.pi) * self._n_angle
        )
        i0 = np.floor(angle_index).astype(int)
        ti = angle_index - i0
        i0 %= self._n_angle
        i1 = (i0 + 1) % self._n_angle
        weights = (
            ((1 - ti) * (1 - tj), i0, j0),
            (ti * (1 - tj), i1, j0),
            ((1 - ti) * tj, i0, j1),
            (ti * tj, i1, j1),
        )
        edge_distance = sum(w * self._edge_distance[i, j] for w, i, j in weights)
        ratio = np.hypot(delta_r, delta_z) / edge_distance
        inside = ratio < 1.0
        rho = np.array(ratio, dtype=float)
        if np.any(inside):
            radial_index = ratio[inside] * (self._n_radial - 1)
            k0 = np.minimum(np.floor(radial_index).astype(int), self._n_radial - 2)
            tk = radial_index - k0
            value = np.zeros(k0.shape)
            for w, i, j in weights:
                w, i, j = w[inside], i[inside], j[inside]
                value += w * (
                    (1 - tk) * self._rho[k0, i, j] + tk * self._rho[k0 + 1, i, j]
                )
            rho[inside] = value
        return rho

    def density(self, xyz: jt.Float[np.ndarray, "n_points 3"]) -> np.ndarray:
        """Relative source density, the source profile at rho inside the last closed
        flux surface and zero outside it."""
        rho = self.normalized_effective_radius(xyz)
        inside = rho < 1.0
        density = np.zeros(rho.shape)
        density[inside] = np.interp(rho[inside], self._profile_rho, self._profile)
        return density


def _inward_hemisphere_quadrature(
    n_polar: int, n_azimuthal: int
) -> tuple[
    jt.Float[np.ndarray, "n_directions 3"], jt.Float[np.ndarray, " n_directions"]
]:
    """Directions in the local frame of a wall point (the third axis is the outward
    normal) that point into the wall, and the weights of the integral of
    |cos(angle to the normal)| over that hemisphere."""
    mu, mu_weights = np.polynomial.legendre.leggauss(n_polar)
    # Map from [-1, 1] to |cos| in [0, 1].
    mu = 0.5 * (mu + 1.0)
    mu_weights = 0.5 * mu_weights
    azimuth = 2 * np.pi * (np.arange(n_azimuthal) + 0.5) / n_azimuthal
    mu_grid, azimuth_grid = np.meshgrid(mu, azimuth, indexing="ij")
    sin_angle = np.sqrt(1.0 - mu_grid**2)
    directions = np.stack(
        (
            sin_angle * np.cos(azimuth_grid),
            sin_angle * np.sin(azimuth_grid),
            -mu_grid,
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = (mu_weights[:, None] * mu_grid * (2 * np.pi / n_azimuthal)).reshape(-1)
    return directions, weights


def _integrate_along_rays(
    origins: jt.Float[np.ndarray, "n_points 3"],
    unit_normals: jt.Float[np.ndarray, "n_points 3"],
    directions: jt.Float[np.ndarray, "n_directions 3"],
    direction_weights: jt.Float[np.ndarray, " n_directions"],
    source_density: Callable[[np.ndarray], np.ndarray],
    wall_normalized_radius: Callable[[np.ndarray], np.ndarray],
    step: float,
    n_steps: int,
    tolerance: float = 1e-4,
    n_points_per_chunk: int = 32,
    n_steps_per_block: int = 16,
) -> jt.Float[np.ndarray, " n_points"]:
    """For each wall point, the weighted sum over directions of the integral of the
    source density along the ray, up to where the ray first leaves the wall.

    A point of a ray is inside the wall if its normalized radius with respect to the
    wall is at most that of the ray's origin (1 up to the interpolation error of the
    wall table), plus `tolerance`. Comparing with the origin's own value keeps the
    first steps of rays that start on the wall, in particular grazing ones, from
    being cut off by that interpolation error.
    """
    result = np.zeros(len(origins))
    for start in range(0, len(origins), n_points_per_chunk):
        chunk = slice(start, start + n_points_per_chunk)
        rays = _rotate_to_normals(directions, unit_normals[chunk])
        origin = origins[chunk][:, np.newaxis, :]
        threshold = (
            np.maximum(wall_normalized_radius(origins[chunk]), 1.0) + tolerance
        )[:, np.newaxis, np.newaxis]
        line_integral = np.zeros(rays.shape[:2])
        still_inside = np.ones(rays.shape[:2], dtype=bool)
        for first_step in range(0, n_steps, n_steps_per_block):
            k = np.arange(first_step, min(first_step + n_steps_per_block, n_steps))
            s = (k + 0.5) * step
            points = (
                origin[:, :, np.newaxis, :]
                + s[np.newaxis, np.newaxis, :, np.newaxis] * rays[:, :, np.newaxis, :]
            )
            inside = np.logical_and.accumulate(
                wall_normalized_radius(points) <= threshold, axis=-1
            )
            inside &= still_inside[..., np.newaxis]
            density = np.zeros(inside.shape)
            density[inside] = source_density(points[inside])
            line_integral += np.sum(density, axis=-1) * step
            still_inside = inside[..., -1]
            if not np.any(still_inside):
                break
        result[chunk] = line_integral @ direction_weights
    return result


def _rotate_to_normals(
    directions: jt.Float[np.ndarray, "n_directions 3"],
    unit_normals: jt.Float[np.ndarray, "n_points 3"],
) -> jt.Float[np.ndarray, "n_points n_directions 3"]:
    """Express local-frame directions (third axis = normal) in global coordinates."""
    helper = np.where(
        np.abs(unit_normals[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]
    )
    tangent_1 = np.cross(helper, unit_normals)
    tangent_1 /= np.linalg.norm(tangent_1, axis=-1, keepdims=True)
    tangent_2 = np.cross(unit_normals, tangent_1)
    frame = np.stack((tangent_1, tangent_2, unit_normals), axis=-2)
    return np.einsum("dk,pkj->pdj", directions, frame)


def _cross_section_centre(
    surface: surface_rz_fourier.SurfaceRZFourier, phi: jt.Float[np.ndarray, " n_phi"]
) -> jt.Float[np.ndarray, "n_phi 2"]:
    """The m = 0 part of the surface, (R, Z)_0(phi), i.e. the poloidal average of the
    cross section at each phi."""
    # A uniform grid with more points than the largest poloidal mode averages all
    # m > 0 terms to zero exactly.
    n_theta = 2 * surface.max_poloidal_mode + 1
    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    theta_phi = np.stack(np.meshgrid(theta, phi, indexing="ij"), axis=-1)
    return np.mean(surface_rz_fourier.evaluate_points_rz(surface, theta_phi), axis=0)


def _evaluate_drz_dtheta(
    surface: surface_rz_fourier.SurfaceRZFourier,
    theta_phi: jt.Float[np.ndarray, "*dims 2"],
) -> jt.Float[np.ndarray, "*dims 2"]:
    dxyz_dtheta = surface_rz_fourier.evaluate_dxyz_dtheta(surface, theta_phi)
    phi = theta_phi[..., 1]
    dr_dtheta = dxyz_dtheta[..., 0] * np.cos(phi) + dxyz_dtheta[..., 1] * np.sin(phi)
    return np.stack((dr_dtheta, dxyz_dtheta[..., 2]), axis=-1)


class _StarShapedSections:
    """Polar-coordinate table of a toroidal surface whose cross sections are
    star-shaped about their centres, used to locate points relative to it."""

    def __init__(
        self,
        surface: surface_rz_fourier.SurfaceRZFourier,
        name: str,
        n_theta: int = 512,
        n_phi_per_period: int = 512,
        n_polar_angle: int = 512,
    ):
        self._period = 2 * np.pi / surface.n_field_periods
        self._n_phi = n_phi_per_period
        self._n_angle = n_polar_angle
        phi = self._period * np.arange(n_phi_per_period) / n_phi_per_period
        theta_phi = surface_utils.make_theta_phi_grid(
            n_theta, n_phi_per_period, phi_upper_bound=self._period
        )
        rz = surface_rz_fourier.evaluate_points_rz(surface, theta_phi)
        self._centre = _cross_section_centre(surface, phi)
        delta = rz - self._centre[np.newaxis, :, :]
        drz_dtheta = _evaluate_drz_dtheta(surface, theta_phi)
        cross = delta[..., 0] * drz_dtheta[..., 1] - delta[..., 1] * drz_dtheta[..., 0]
        if not (np.all(cross > 0.0) or np.all(cross < 0.0)):
            raise ValueError(
                f"The cross sections of {name} are not star-shaped about their "
                "centres (the m = 0 part of the surface), which this model requires."
            )
        angle = np.arctan2(delta[..., 1], delta[..., 0])
        radius = np.linalg.norm(delta, axis=-1)
        polar_angle = 2 * np.pi * np.arange(n_polar_angle) / n_polar_angle - np.pi
        self._radius = np.empty((n_polar_angle, n_phi_per_period))
        for j in range(n_phi_per_period):
            order = np.argsort(angle[:, j])
            self._radius[:, j] = np.interp(
                polar_angle, angle[order, j], radius[order, j], period=2 * np.pi
            )

    def normalized_radius(
        self, xyz: jt.Float[np.ndarray, "*dims 3"]
    ) -> jt.Float[np.ndarray, "*dims"]:
        """Distance of each point from the centre of the cross section at its phi,
        divided by the distance of the surface in the same direction: < 1 inside the
        surface and > 1 outside it."""
        phi_index = (
            np.mod(np.arctan2(xyz[..., 1], xyz[..., 0]), self._period)
            / self._period
            * self._n_phi
        )
        j0 = np.floor(phi_index).astype(int)
        tj = phi_index - j0
        j0 %= self._n_phi
        j1 = (j0 + 1) % self._n_phi
        centre_r = (1 - tj) * self._centre[j0, 0] + tj * self._centre[j1, 0]
        centre_z = (1 - tj) * self._centre[j0, 1] + tj * self._centre[j1, 1]
        delta_r = np.hypot(xyz[..., 0], xyz[..., 1]) - centre_r
        delta_z = xyz[..., 2] - centre_z
        angle_index = (
            (np.arctan2(delta_z, delta_r) + np.pi) / (2 * np.pi) * self._n_angle
        )
        i0 = np.floor(angle_index).astype(int)
        ti = angle_index - i0
        i0 %= self._n_angle
        i1 = (i0 + 1) % self._n_angle
        surface_radius = (
            (1 - ti) * (1 - tj) * self._radius[i0, j0]
            + ti * (1 - tj) * self._radius[i1, j0]
            + (1 - ti) * tj * self._radius[i0, j1]
            + ti * tj * self._radius[i1, j1]
        )
        return np.hypot(delta_r, delta_z) / surface_radius
