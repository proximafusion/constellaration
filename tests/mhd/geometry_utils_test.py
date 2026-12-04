import jax
import jax.numpy as jnp
import numpy as np
import pytest
import vmecpp

from constellaration import initial_guess
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import geometry_utils
from tests.equilibrium_reference_test import NAMES, reference_inputs


def test_surface_zero_triangularity() -> None:
    surface = initial_guess.generate_rotating_ellipse(
        aspect_ratio=10.0,
        elongation=3.0,
        rotational_transform=0.1,
        n_field_periods=2,
    )
    average_triangularity = geometry_utils.average_triangularity(
        surface=surface,
        n_poloidal_points=201,
    )
    np.testing.assert_allclose(
        average_triangularity,
        0.0,
        atol=5e-3,
    )


@pytest.mark.parametrize(("second_harmonic", "expected"), [(0.0, 0.0), (-0.5, -4 / 9)])
def test_triangularity_is_independent_of_the_poloidal_seam(second_harmonic, expected):
    with vmecpp.enable_x64(True):
        for sign in (-1.0, 1.0):
            value = geometry_utils._triangularity(
                jnp.array([10.0, sign, second_harmonic]),
                jnp.array([0.0, sign, 0.0]),
                jnp.arange(3),
                jnp.zeros(3),
                nfp=1,
                n_theta=11,
            )
            np.testing.assert_allclose(value, expected, atol=1e-12)


def test_triangularity_gradient_includes_shift_of_height_maximum() -> None:
    # R = 10 + cos(theta), Z = sin(theta) + b sin(2 theta). At b=0 the
    # height maximum is at pi/2 and d(theta_max)/db = -2. The radial width
    # is 2, giving d(triangularity)/db = -2.
    def triangularity(b: jax.Array) -> jax.Array:
        return geometry_utils._triangularity(
            jnp.array([10.0, 1.0, 0.0]),
            jnp.stack((jnp.zeros_like(b), jnp.ones_like(b), b)),
            jnp.arange(3),
            jnp.zeros(3),
            nfp=1,
            n_theta=11,
        )

    with vmecpp.enable_x64(True):
        derivative = jax.jit(jax.grad(triangularity))(jnp.array(0.0))
    np.testing.assert_allclose(derivative, -2.0, atol=1e-12)


def test_area_matches_dense_quadrature_with_aliasing():
    rng = np.random.default_rng(42)
    coefficients = rng.normal(size=(4, 5, 9))

    def area(c):
        surface = surface_rz_fourier.SurfaceRZFourier.model_construct(
            n_field_periods=3,
            is_stellarator_symmetric=False,
            r_cos=c[0],
            z_sin=c[1],
            r_sin=c[2],
            z_cos=c[3],
        )
        return surface_rz_fourier.compute_mean_cross_sectional_area(surface, 8, 10)

    def dense_area(c):
        theta, phi = (2 * jnp.pi * jnp.arange(n) / n for n in (7, 9))
        m, n = jnp.arange(5)[:, None], jnp.arange(-4, 5)
        phase = theta[:, None, None, None] * m - phi[None, :, None, None] * n * 3
        cos, sin = jnp.cos(phase), jnp.sin(phase)
        r = (c[0] * cos + c[2] * sin).sum(axis=(-2, -1))
        z_theta = (m * (c[1] * cos - c[3] * sin)).sum(axis=(-2, -1))
        return 2 * jnp.pi * jnp.abs(jnp.mean(r * z_theta))

    with vmecpp.enable_x64(True):
        c = jnp.asarray(coefficients)
        for transform in (lambda f: f, jax.grad):
            np.testing.assert_allclose(
                jax.jit(transform(area))(c),
                jax.jit(transform(dense_area))(c),
                rtol=2e-12,
                atol=2e-12,
            )


@pytest.mark.parametrize("name", NAMES)
def test_boundary_geometry_gradients(name):
    surface, mhd, _ = reference_inputs(name)
    with vmecpp.enable_x64(True):
        area = surface_rz_fourier.compute_mean_cross_sectional_area
        np.testing.assert_allclose(
            area(surface), mhd.boundary_toroidal_flux, rtol=1e-12
        )
        for metric in (area, geometry_utils.average_triangularity):
            value = jax.jit(metric)
            derivative = jax.jit(jax.grad(metric))(surface)
            assert derivative.n_field_periods == surface.n_field_periods
            for step in (1e-4, 5e-5):
                r = surface.r_cos
                direction = np.zeros_like(r)
                direction[1, surface.max_toroidal_mode] = 1
                plus = surface.model_copy(update={"r_cos": r + step * direction})
                minus = surface.model_copy(update={"r_cos": r - step * direction})
                fd = (value(plus) - value(minus)) / (2 * step)
                np.testing.assert_allclose(
                    derivative.r_cos[1, surface.max_toroidal_mode],
                    fd,
                    rtol=1e-3,
                    atol=2e-7,
                )
