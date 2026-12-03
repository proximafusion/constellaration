"""Interpolation on VMEC's full and staggered radial meshes."""

import jax
import jax.numpy as jnp


def interpolate(coefficients: jax.Array, s: jax.Array, *, half: bool) -> jax.Array:
    """Local cubic interpolation on the uniform full or staggered VMEC mesh."""
    ns = coefficients.shape[-1]
    x = s * (ns - 1) + (0.5 if half else 0.0)
    start = jnp.clip(jnp.floor(x).astype(int) - 1, int(half), ns - 4)
    t = x - start
    weights = jnp.array(
        [
            -(t - 1) * (t - 2) * (t - 3) / 6,
            t * (t - 2) * (t - 3) / 2,
            -t * (t - 1) * (t - 3) / 2,
            t * (t - 1) * (t - 2) / 6,
        ]
    )
    values = jax.lax.dynamic_slice_in_dim(coefficients, start, 4, axis=-1)
    return values @ weights
