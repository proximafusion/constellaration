# Metric reference fixtures

These three cases check equilibrium, Boozer spectrum, and metric regressions.
Values were pinned in PR #148 using VMEC++ 0.5.4 and BOOZ_XFORM 0.0.9.
The first two boundaries come from `tests/geometry/test_data`; the finite-beta
case uses the seed in `tests/mhd/finite_beta_metrics_test.py`. Each case stores
its inputs, solved `wout.nc`, Boozer spectra, and expected `metrics.json`.

The `.nc` and `.npz` files use Git LFS. If they are missing or appear as
pointer files, install Git LFS and run `git lfs pull` before running the tests.

## Nemov Γ_c benchmark

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python -m optimization_examples.benchmark_nemov_gamma_c
```

This compares the JAX PEST-trace implementation with DESC's public Nemov
`GammaC(use_bounce1d=True)` on all three pinned equilibria. Both use
`s = 0.25, 0.5, 0.75`, eight field lines, one full toroidal transit, 100 trace
intervals, 24 pitch nodes and 24 bounce quadrature nodes.

**Native** compares the pinned wout to its DESC Fourier–Zernike fit.
**Matched** resamples that fit onto the wout's radial mesh before evaluating
JAX; it separates the metric comparison from most equilibrium representation
error. Neither path re-solves the equilibrium. Absolute tolerances are
0.020 (native) and 0.004 (matched), not high-fidelity convergence targets.

| Fixture | Max native error | Max matched error | JAX matched warm | DESC warm |
| --- | ---: | ---: | ---: | ---: |
| `boundary_1` | 0.004614 | 0.003509 | 0.355 s | 1.029 s |
| `boundary_2` | 0.005457 | 0.001447 | 0.240 s | 0.817 s |
| `finite_beta` | 0.016619 | 0.000292 | 0.057 s | 0.444 s |

Observed with DESC 0.17.1 and JAX 0.9.2 in float64 on an Intel Core Ultra 7
155H (six logical CPUs). Warm times are medians of three synchronized
evaluations, excluding fitting, setup, and JIT compilation. Marginal bounce
points can move into or out of a finite trace; derivatives are local to the
sampled well topology.
