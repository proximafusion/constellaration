import jax.numpy as jnp
import numpy as np

from constellaration.geometry import radial_profile


def test_jax_profile_arithmetic():
    profile = radial_profile.InterpolatedRadialProfile(
        rho=jnp.array([0.0, 0.5, 1.0]), values=jnp.array([1.0, 2.0, 4.0])
    )
    other = radial_profile.InterpolatedRadialProfile(
        rho=np.array([0.0, 0.5, 1.0]), values=np.array([2.0, 4.0, 8.0])
    )
    np.testing.assert_allclose((profile + other).values, [3, 6, 12])
    np.testing.assert_allclose((profile * other).values, [2, 8, 32])
    np.testing.assert_allclose((other / profile).values, [2, 2, 2])
    np.testing.assert_allclose((2 * profile).values, [2, 4, 8])
    np.testing.assert_allclose((4 / profile).values, [4, 2, 1])

    coarse = radial_profile.InterpolatedRadialProfile(
        rho=np.array([0.0, 1.0]), values=np.array([1.0, 3.0])
    )
    combined = profile + coarse
    np.testing.assert_allclose(combined.rho, [0, 0.5, 1])
    np.testing.assert_allclose(combined.values, [2, 4, 7])
