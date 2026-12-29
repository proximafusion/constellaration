# Adjoint SLSQP baselines

Each launcher starts from a rotating ellipse. The JSON files contain the final
designs, so you can score them without running the optimization.

| Problem | Launcher | Saved submission | Score |
| --- | --- | --- | ---: |
| Maximum beta | [Five field periods](launch_slsqp_maximum_beta_stellarator.py) | [max_beta.json](baselines/max_beta.json) | 0.13166938 |
| Geometrical | [Three field periods](launch_slsqp_geometric_problem.py) | [geometrical.json](baselines/geometrical.json) | 0.98148415 |
| Simple to build | [Three field periods](launch_slsqp_simple_to_build_stellarator.py) | [simple_to_build.json](baselines/simple_to_build.json) | 0.62734484 |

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

## Reproducing a search

The reference runs used Python 3.12 on CPU, JAX 0.10.0, NumPy 2.2.6,
SciPy 1.18.1, SIMSOPT 1.11.1, VMEC++ 0.9.4 and booz-xform-jax 0.5.3.
Use a single thread for OpenMP, OpenBLAS and MKL. Long optimizations can take
hours. Floating-point differences can change the trajectory and feasibility
even with the same seed. The scores above refer to the saved designs.
