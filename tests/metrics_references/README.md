# Metric reference fixtures

These three cases check equilibrium, Boozer spectrum, and metric regressions.
Values were pinned in PR #148 using VMEC++ 0.5.4 and BOOZ_XFORM 0.0.9.
The first two boundaries come from `tests/geometry/test_data`; the finite-beta
case uses the seed in `tests/mhd/finite_beta_metrics_test.py`. Each case stores
its inputs, solved `wout.nc`, Boozer spectra, and expected `metrics.json`.

The `.nc` and `.npz` files use Git LFS. If they are missing or appear as
pointer files, install Git LFS and run `git lfs pull` before running the tests.

## Low-resolution Nemov Γ_c benchmark

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python -m optimization_examples.benchmark_nemov_gamma_c
```

This compares the JAX Boozer-coordinate implementation with DESC's Nemov
`GammaC` on the same pinned wouts, without a new equilibrium solve. Both use
8 field lines, one full toroidal transit, 128 bounce-search intervals,
32 midpoint pitches and 32 bounce quadrature nodes. Values are compared at
the same native half-grid surfaces (`s = 0.25, 0.505102, 0.75`).

Observed on an Intel Core Ultra 7 155H (6 logical CPUs, float64, JAX 0.9.2,
DESC 0.17.1, jax-finufft 1.3.0). Warm timings are medians of three synchronized
evaluations, including field-coordinate mapping but excluding setup/loading.

| Fixture | Max absolute error | Absolute tolerance | JAX warm | DESC warm |
| --- | ---: | ---: | ---: | ---: |
| `boundary_1` | 0.009423 | 0.010 | 0.207 s | 0.528 s |
| `boundary_2` | 0.002381 | 0.003 | 0.224 s | 0.525 s |
| `finite_beta` | 0.018158 | 0.020 | 0.053 s | 0.728 s |

The tolerances cover a low-resolution value comparison, not roundoff or a
convergence claim. DESC fits the wout to Fourier–Zernike polynomials and
traces in PEST coordinates. The JAX implementation uses VMEC's magnetic
spectrum, finite radial differences in Boozer coordinates, and local cubic
bounce interpolation. The trace and pitch grids can change the set of
complete wells; gradients are local to the sampled well topology.
