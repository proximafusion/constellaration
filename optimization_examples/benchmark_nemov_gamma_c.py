"""Compare low-resolution Nemov Γ_c against DESC on pinned equilibria.

Run: python -m optimization_examples.benchmark_nemov_gamma_c
"""

import argparse
import time
from pathlib import Path

import desc
import jax
import numpy as np
from desc.grid import LinearGrid
from desc.objectives import GammaC
from desc.vmec import VMECIO
from vmecpp import enable_x64

from constellaration.mhd import vmec_utils
from constellaration.omnigeneity import gamma_c

REFERENCES = Path(__file__).parents[1] / "tests" / "metrics_references"
# Absolute tolerances reflect the different field representations (not roundoff).
TOLERANCES = {"boundary_1": 0.010, "boundary_2": 0.003, "finite_beta": 0.020}


def _measure(evaluate, repeats=3):
    start = time.perf_counter()
    result = evaluate().block_until_ready()
    cold = time.perf_counter() - start
    warm = []
    for _ in range(repeats):
        start = time.perf_counter()
        evaluate().block_until_ready()
        warm.append(time.perf_counter() - start)
    return np.asarray(result), cold, np.median(warm)


def benchmark(case):
    path = REFERENCES / case / "wout.nc"
    wout = vmec_utils.VmecppWOut.from_wout_file(path)
    settings = gamma_c.GammaCSettings(n_field_lines=8)
    s, evaluate = gamma_c.make_gamma_c(wout, (0.25, 0.5, 0.75), settings)

    # Fit the pinned equilibrium to Fourier–Zernike without re-solving it:
    # re-solving would conflate changes in equilibrium with metric differences.
    eq = VMECIO.load(path, L=16)
    objective = GammaC(
        eq,
        grid=LinearGrid(rho=np.sqrt(s), M=24, N=24, NFP=eq.NFP, sym=False),
        X=16,
        Y=32,
        Y_B=settings.n_toroidal_points,
        alpha=np.linspace(0, 2 * np.pi, settings.n_field_lines, endpoint=False),
        num_transit=settings.n_toroidal_transits,
        num_pitch=settings.n_pitch_angles,
        num_quad=settings.n_bounce_quadrature_points,
        num_well=16,
        pitch_batch_size=4,
        Nemov=True,
    )
    objective.build(verbose=0)
    desc_evaluate = jax.jit(objective.compute)
    params = eq.params_dict

    actual, gcold, gwarm = _measure(lambda: evaluate(wout))
    expected, dcold, dwarm = _measure(lambda: desc_evaluate(params))
    error = np.abs(actual - expected)
    print(f"\n{case}:        s        JAX       DESC  abs error")
    for row in zip(s, actual, expected, error, strict=True):
        print(" " * 12 + "  ".join(f"{v:9.6f}" for v in row))
    print(
        f"JAX: {gcold:.3f}s cold, {gwarm:.3f}s warm; "
        f"DESC: {dcold:.3f}s cold, {dwarm:.3f}s warm",
        flush=True,
    )
    np.testing.assert_allclose(actual, expected, atol=TOLERANCES[case], rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=TOLERANCES, action="append")
    args = parser.parse_args()
    print(f"DESC {desc.__version__}, JAX {jax.__version__}, {jax.default_backend()}")
    with enable_x64(True):
        for case in args.case or TOLERANCES:
            benchmark(case)


if __name__ == "__main__":
    main()
