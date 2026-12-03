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
`s = 0.25, 0.5, 0.75`, 32 field lines, one full toroidal transit, 128 trace
intervals, 32 pitch nodes, 32 bounce quadrature nodes, and a 96-point angular
resolution for field extrema.

DESC 0.17.1's `VMECIO.load` fits the half-grid `lmns` coefficients at full-grid
radii. The benchmark refits just λ from `lmns_full`, which is available in
these public wouts. It leaves DESC's objective unchanged. **Native** compares
the pinned wout to this fit. **Matched** resamples the corrected fit onto the
VMEC radial mesh before calling JAX. No path re-solves the equilibrium.

| Fixture | Native vs raw DESC | Native vs corrected DESC | Matched vs corrected DESC |
| --- | ---: | ---: | ---: |
| `boundary_1` | 0.004324 | 0.005434 | 0.002865 |
| `boundary_2` | 0.002965 | 0.002597 | 0.001151 |
| `finite_beta` | 0.020014 | 0.001030 | 0.001155 |

Entries are maximum absolute errors over the three surfaces, with DESC 0.17.1
and JAX 0.9.2 in float64. At `finite_beta`, `s = 0.75`, substituting only the raw
DESC λ in the native calculation changed Γ_c from `0.303190` to `0.283389`
(raw DESC: `0.283176`). Refitting λ on the correct mesh makes DESC return
`0.302979`. The change in λ affects the reconstructed field and the radial
field derivatives in the poloidal drift integral.

The largest matched residual is `boundary_1` at `s = 0.25`. On the same
trace, |B| agrees to a relative RMS error of `5.1e-8`, but its radial
slope and the poloidal drift term K differ by about 2%. Substituting DESC's
drift terms alone changes Γ_c from `0.072799` to `0.069934`, matching DESC
at the printed precision. The residual is therefore primarily in estimating
radial derivatives, rather than evaluating the bounce integral. Resampling
at 197 and 393 radial points reduces the matched result to `0.070203` and
`0.070002`, respectively, against DESC's `0.069934` (reproduce with
`--case boundary_1 --matched-radial-factor 2` or `4`). Marginal wells can
still enter or leave a finite trace.

Absolute tolerances against corrected DESC are 0.008 (native) and 0.004
(matched), not convergence targets. Warm times are medians of three synchronized
evaluations, excluding fitting, setup, and JIT compilation.
