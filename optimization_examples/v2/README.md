# Adjoint SLSQP baselines

Each launcher starts from a rotating ellipse. The JSON files contain the final
designs, so you can score them without running the optimization.

| Problem | Launcher | Saved submission | Score |
| --- | --- | --- | ---: |
| Maximum beta | [Five field periods](launch_slsqp_maximum_beta_stellarator.py) | [max_beta.json](baselines/max_beta.json) | 0.13166938 |
| Geometrical | [Three field periods](launch_slsqp_geometric_problem.py) | [geometrical.json](baselines/geometrical.json) | 0.98148415 |
| Simple to build | [Three field periods](launch_slsqp_simple_to_build_stellarator.py) | [simple_to_build.json](baselines/simple_to_build.json) | 0.62734484 |
| Compact finite beta | [Three field periods](launch_slsqp_simple_to_build_finite_beta_stellarator.py) | [simple_to_build_finite_beta.json](baselines/simple_to_build_finite_beta.json) | 0.19584709 |
| MHD-stable | [Rotating ellipses](launch_slsqp_mhd_stable_stellarator.py) | [mhd_stable.json](baselines/mhd_stable.json) | 216.38834 |

## Run and score

Install the package from this checkout and run commands from the repository root.
For example, to optimize the boundary and pressure profile for maximum beta, run

```bash
python optimization_examples/v2/launch_slsqp_maximum_beta_stellarator.py
```

This writes `max_beta_candidate.json`. To score the saved reference with the
leaderboard evaluator, run the following in a fresh process. To check your run,
replace the path with `max_beta_candidate.json`.

```bash
PYTHONPATH=leaderboard JAX_ENABLE_X64=True python -c '
from pathlib import Path
from evaluation import evaluate_problem

path = Path("optimization_examples/v2/baselines/max_beta.json")
print(evaluate_problem("max_beta", path.read_text()).model_dump_json(indent=2))
'
```

The maximum-beta reference reaches 13.16694% volume-averaged beta with zero
constraint violation. The 121-iteration cap selects the endpoint. SLSQP can
move out of the feasible set if it runs longer. The search uses a cheaper fit
of the Dudt distance and smooth mirror extrema. Always check the saved design
with the benchmark, which fits both symmetry planes and samples the extrema.

For the geometrical problem the six-mode search converged after 53 iterations
with zero constraint violation. The launcher writes `geometrical_candidate.json`.
To score a different example, use the saved submission name without its `.json` extension
as the problem name in `evaluate_problem`.

The simple-to-build example stops after 65 iterations. The saved design passes
the Dudt bound. Its maximum normalized violation of 0.00736 comes from the
mirror ratio and is within this problem's 1% tolerance. Running from the same
ellipse on another CPU gave a score of 0.62731.

## MHD-stable

The [launcher](launch_slsqp_mhd_stable_stellarator.py) runs 17 independent SLSQP
searches and writes the list to `mhd_stable_candidates.json`. Each row of
`SEARCHES` gives the rotating ellipse, aspect ratio cap, iteration limit,
Dudt well modes, mirror margin and spectral width weight.

To run just the first search, use

```bash
python optimization_examples/v2/launch_slsqp_mhd_stable_stellarator.py --index 0
```

Omit `--index` to run the full list sequentially. To run in parallel, start
one process per index from 0 to 16.
Each writes a one-element list to `mhd_stable_candidate_<index>.json`.
To combine these files in index order and score them as one submission, run

```bash
PYTHONPATH=leaderboard JAX_ENABLE_X64=True python -c '
import json
from pathlib import Path
from evaluation import evaluate_problem

paths = [Path(f"mhd_stable_candidate_{i}.json") for i in range(17)]
designs = [json.loads(p.read_bytes())[0] for p in paths]
raw = json.dumps(designs, indent=2)
Path("mhd_stable_candidates.json").write_text(raw)
print(evaluate_problem("mhd_stable", raw).model_dump_json(indent=2))
'
```

We tried aspect ratio caps from 7 to 20 and kept feasible, nondominated
designs. The cap applies only during optimization. The search smooths the
extrema of the magnetic field, which can underestimate the mirror ratio.
A margin of 0.006, for example, targets 0.244 during optimization. The
benchmark still uses sampled extrema, the 0.25 bound and the existing 1%
tolerance. The Dudt limit remains 1e-5.

The saved designs span measured aspect ratios 8.00 to 19.50. Together they
score 216.38834 in hypervolume. The best single design scores 125.73155.
The reference point is aspect ratio 20 and normalized gradient length −1.

The reference replays used Linux workers with `vm.max_map_count` set to
1,048,576. Long searches can exhaust the default limit of 65,530 memory
mappings when JAX compiles successive Jacobians. If LLVM reports an
allocation failure with free RAM, check the per-process mapping limit.

## Compact finite beta

The compact example starts from a three-period rotating ellipse and optimizes
the boundary and pressure together. The first stage uses a reduced Dudt fit.
At [accepted step 106](checkpoints/compact_step_106.json), elongation was
5.000561, just outside the limit of 5. This checkpoint scores zero.

The launcher restarts SLSQP in standard orientation for two iterations. It
uses a tighter VMEC solve, the full Dudt fit on the half-period plane and
small margins on the search constraints. The saved design has elongation
4.99990, volume-averaged beta 2.00083% and zero violation under the unchanged
benchmark, which checks both symmetry planes.

To repeat only the short second stage, run

```bash
python optimization_examples/v2/launch_slsqp_simple_to_build_finite_beta_stellarator.py --from-checkpoint
```

Omit `--from-checkpoint` to run both stages. The first stage uses a limit of 106
iterations. The number of distinct accepted steps can vary across runs.
Both commands write `simple_to_build_finite_beta_candidate.json`.

## Reproducing a search

The reference runs used Python 3.12 on CPU, JAX 0.10.0, NumPy 2.2.6,
SciPy 1.18.1, SIMSOPT 1.11.1, VMEC++ 0.9.4 and booz-xform-jax 0.5.3.
Use a single thread for OpenMP, OpenBLAS and MKL. Long optimizations can take
hours. Floating-point differences can change the trajectory and feasibility
even with the same seed. The scores above refer to the saved designs.
