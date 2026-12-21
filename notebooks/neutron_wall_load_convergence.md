# Resolution sensitivity of the stellarator wall load

Run from the repository root with the project environment and Matplotlib installed.

```sh
PYTHONPATH=src MPLBACKEND=Agg python notebooks/neutron_wall_load_convergence.py
```

The script solves the low-fidelity VMEC equilibrium for test_boundary_1.json once.
It scales each cross section of the wall by 1.2 about its Fourier centre and emits
1 MW uniformly inside the last closed flux surface. The shared reference uses
8 × 32 directions, 40 midpoint steps per minor radius and 16 × 8 wall points
per field period. Each column varies only one of those groups. CSV sweep IDs
0, 1 and 2 correspond to the columns from left to right. The CSV stores the
signed fractional power error, while the plot shows its magnitude in percent.

![Peak, peaking factor and power balance by resolution](neutron_wall_load_convergence.png)

The last angular refinement from 12 × 48 to 16 × 64 changes the peak by
0.75%. Doubling from 40 to 80 ray steps changes it by 0.13%.
Refining the wall from 24 × 12 to 32 × 16 changes the peak by 1.55% and
the peaking factor by 1.50%. The finest wall in that sweep has a 0.031%
absolute power error. An integrated power check can therefore miss local
sensitivity to where the grid samples the maximum.

These are successive differences on one geometry, not error bounds.
The peak oscillates across grids and the power error increases slightly
in the ray-step sweep. The study does not establish sub-percent accuracy
for the peak, joint convergence of all settings, or convergence for other
source profiles. The test suite checks nonuniform source normalization
and the volume-based radius separately.
