"""Compare low-resolution JAX and DESC Nemov Γ_c on pinned VMEC equilibria."""

import argparse
import time
from pathlib import Path

import desc
import jax
import numpy as np
from desc.grid import LinearGrid
from desc.objectives import GammaC
from desc.vmec import VMECIO
from desc.vmec_utils import ptolemy_identity_rev, zernike_to_fourier
from vmecpp import enable_x64  # pyright: ignore[reportAttributeAccessIssue]

from constellaration.mhd import vmec_utils
from constellaration.omnigeneity import gamma_c

REFERENCES = Path(__file__).parents[1] / "tests" / "metrics_references"
CASES = ("boundary_1", "boundary_2", "finite_beta")
MATCHED_TOLERANCE = 0.004
NATIVE_TOLERANCE = 0.020


def _resample(eq, wout):
    """Sample DESC's fitted geometry on the wout's radial grids without solving."""
    full = np.linspace(0, 1, wout.ns)
    half = np.r_[0, (np.arange(wout.ns - 1) + 0.5) / (wout.ns - 1)]

    def fourier(coefficients, basis, s, sine):
        m, n, ss, cc = ptolemy_identity_rev(
            *zernike_to_fourier(coefficients, basis, np.sqrt(s))
        )
        return m, n, (ss if sine else cc).T

    m, n, r = fourier(eq.R_lmn, eq.R_basis, full, sine=False)
    mz, nz, z = fourier(eq.Z_lmn, eq.Z_basis, full, sine=True)
    ml, nl, lam = fourier(eq.L_lmn, eq.L_basis, half, sine=True)
    np.testing.assert_array_equal((mz, nz), (m, n))
    np.testing.assert_array_equal((ml, nl), (m, n))
    return wout.model_copy(
        update=dict(
            xm=m,
            xn=n * eq.NFP,
            rmnc=r,
            zmns=z,
            lmns=lam,
            iotas=np.asarray(eq.iota(np.sqrt(half))),
        )
    )


def _measure(evaluate):
    start = time.perf_counter()
    result = evaluate().block_until_ready()
    cold = time.perf_counter() - start
    warm = []
    for _ in range(3):
        start = time.perf_counter()
        evaluate().block_until_ready()
        warm.append(time.perf_counter() - start)
    return np.asarray(result), cold, np.median(warm)


def benchmark(case):
    path = REFERENCES / case / "wout.nc"
    wout = vmec_utils.vmecppwout_from_wout(vmec_utils.VmecppWOut.from_wout_file(path))
    settings = gamma_c.GammaCSettings()
    s, evaluate = gamma_c.make_gamma_c(wout, (0.25, 0.5, 0.75), settings)

    # Fit the pinned wout without re-solving; a new equilibrium can change Γ_c.
    eq = VMECIO.load(path, L=16)
    matched_wout = _resample(eq, wout)
    _, matched_evaluate = gamma_c.make_gamma_c(matched_wout, s.tolist(), settings)
    angles = np.linspace(0, 2 * np.pi, settings.n_extrema_points, endpoint=False)
    grid = LinearGrid(
        rho=np.sqrt(s), theta=angles, zeta=angles / eq.NFP, NFP=eq.NFP, sym=eq.sym
    )
    objective = GammaC(
        eq,
        grid=grid,
        use_bounce1d=True,
        Y_B=settings.n_toroidal_points + 1,
        alpha=np.linspace(0, 2 * np.pi, settings.n_field_lines, endpoint=False),
        num_transit=settings.n_toroidal_transits,
        num_pitch=settings.n_pitch_angles,
        num_quad=settings.n_bounce_quadrature_points,
        num_well=settings.max_wells_per_transit * settings.n_toroidal_transits,
        Nemov=True,
    )
    objective.build(verbose=0)
    desc_evaluate = jax.jit(objective.compute)
    params = eq.params_dict

    actual, gcold, gwarm = _measure(lambda: evaluate(wout))
    matched, mcold, mwarm = _measure(lambda: matched_evaluate(matched_wout))
    expected, dcold, dwarm = _measure(lambda: desc_evaluate(params))
    print(f"\n{case}:        s  JAX native  JAX matched       DESC")
    for row in zip(s, actual, matched, expected, strict=True):
        print(" " * 12 + "  ".join(f"{v:9.6f}" for v in row))
    print(
        f"JAX native: {gcold:.3f}s cold, {gwarm:.3f}s warm; "
        f"JAX matched: {mcold:.3f}s cold, {mwarm:.3f}s warm; "
        f"DESC: {dcold:.3f}s cold, {dwarm:.3f}s warm",
        flush=True,
    )
    np.testing.assert_allclose(
        matched, expected, atol=MATCHED_TOLERANCE, rtol=0, equal_nan=False
    )
    np.testing.assert_allclose(
        actual, expected, atol=NATIVE_TOLERANCE, rtol=0, equal_nan=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    print(f"DESC {desc.__version__}, JAX {jax.__version__}, {jax.default_backend()}")
    with enable_x64(True):
        for case in args.case or CASES:
            benchmark(case)


if __name__ == "__main__":
    main()
