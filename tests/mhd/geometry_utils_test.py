import contextlib
import json
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import vmecpp

from constellaration import initial_guess
from constellaration.geometry import surface_rz_fourier
from constellaration.mhd import geometry_utils, vmec_utils
from tests.equilibrium_reference_test import NAMES, REFERENCES, reference_inputs
from tests.utils.vmec_utils_test import (
    assert_directional_derivative,
    grid,
    pinned_case,
    resolved_case,
)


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


def test_max_elongation_refines_an_off_grid_ellipse():
    # Semiaxes a and b(phi) = b0 + b1*cos(3*phi) - c*cos(6*phi).
    # The maximum is at cos(3*phi) = b1/(4*c), off the eight-point grid.
    a, b0, b1, c = 0.25, 0.6, 0.2, 0.1

    def elongation(b1):
        wout = vmec_utils.VmecppWOut.model_construct(
            lasym=False,
            nfp=3,
            xm=np.array([0, 1, 1, 1, 1, 1]),
            xn=np.array([0, -6, -3, 0, 3, 6]),
            rmnc=jnp.array([10.0, 0.0, 0.0, a, 0.0, 0.0])[:, None],
            zmns=jnp.array([0.0, -c / 2, b1 / 2, b0, b1 / 2, -c / 2])[:, None],
            raxis_cc=jnp.array([10.0]),
            zaxis_cs=jnp.zeros(1),
        )
        return geometry_utils.max_elongation(wout, 128, 8)

    with vmecpp.enable_x64(True):
        value, gradient = jax.jit(jax.value_and_grad(elongation))(b1)
    np.testing.assert_allclose(value, (b0 + c + b1**2 / (8 * c)) / a, rtol=3e-8)
    np.testing.assert_allclose(gradient, b1 / (4 * c * a), rtol=5e-4)


@pytest.mark.parametrize("name", NAMES)
def test_elongation_value(name):
    with vmecpp.enable_x64(True):
        wout = vmec_utils.VmecppWOut.model_construct(**pinned_case(name)[2])
        theta, _ = grid(wout.mpol, wout.ntor, wout.nfp)
        actual = geometry_utils.max_elongation(wout, *theta.shape)
    expected = json.loads((REFERENCES / name / "metrics.json").read_text())
    # Continuous perimeter and area quadrature replaces the legacy polygon.
    np.testing.assert_allclose(actual, expected["max_elongation"], rtol=0.045)
    # Reference: the unrefined maximum on a dense, 1025-point toroidal grid.
    np.testing.assert_allclose(
        actual,
        {"boundary_1": 6.76894361, "boundary_2": 6.78196069, "finite_beta": 2.91717022}[
            name
        ],
        rtol=3e-6,
    )


def test_elongation_gradient():
    with resolved_case() as (template, family, modes):
        theta, _ = grid(template.mpol, template.ntor, template.nfp)

        def metric(t):
            _, out = family(t)
            return geometry_utils.max_elongation(
                vmec_utils.VmecppWOut.model_construct(
                    _fields_set=None, **out, **modes, nfp=template.nfp, lasym=False
                ),
                *theta.shape,
            )

        assert_directional_derivative(metric)


@contextlib.contextmanager
def _count_compilations():
    """Count XLA compilations inside the block."""
    compiled: list[str] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if "Finished XLA compilation" in record.getMessage():
                compiled.append(record.getMessage())

    handler = Handler()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    try:
        with jax.log_compiles(True):
            yield compiled
    finally:
        logger.removeHandler(handler)


def _elliptical_wout(scale: float) -> vmec_utils.VmecppWOut:
    return vmec_utils.VmecppWOut.model_construct(
        lasym=False,
        nfp=3,
        xm=np.array([0, 1, 1, 1, 1, 1]),
        xn=np.array([0, -6, -3, 0, 3, 6]),
        rmnc=jnp.array([10.0, 0.0, 0.0, 0.25 * scale, 0.0, 0.0])[:, None],
        zmns=jnp.array([0.0, -0.05, 0.1, 0.6 * scale, 0.1, -0.05])[:, None],
        raxis_cc=jnp.array([10.0]),
        zaxis_cs=jnp.zeros(1),
    )


@pytest.mark.parametrize(
    "metric",
    [
        lambda wout: geometry_utils.max_elongation(wout, 64, 8),
        geometry_utils.equilibrium_average_triangularity,
    ],
    ids=["max_elongation", "equilibrium_average_triangularity"],
)
def test_metric_compiles_once_per_shape(metric):
    # Recompiling on every call grows JAX's caches without bound: the
    # evaluator ran out of memory scoring many boundaries in one process.
    with vmecpp.enable_x64(True):
        metric(_elliptical_wout(1.0))
        with _count_compilations() as compiled:
            metric(_elliptical_wout(1.1))
    assert compiled == []
