---
license: mit
pretty_name: ConStellaration Bench V2 Results
configs:
  - config_name: geometrical
    data_files: geometrical.parquet
  - config_name: simple_to_build
    data_files: simple_to_build.parquet
  - config_name: mhd_stable
    data_files: mhd_stable.parquet
  - config_name: max_beta
    data_files: max_beta.parquet
  - config_name: simple_to_build_finite_beta
    data_files: simple_to_build_finite_beta.parquet
---

# ConStellaration Bench V2 Results

This file is the dataset's README: the sync workflow uploads it as the root
`README.md` of the dataset. Edit it here, not on the Hub.

The scored results of the
[ConStellaration leaderboard](https://huggingface.co/spaces/proxima-fusion/constellaration-bench-v2).
The evaluator writes one row per evaluation, in one Parquet file per problem
(`<problem>.parquet`), and each file is a config in the dataset viewer. The
leaderboard's "full results" links open a result's row here.

## Columns

- `id`: `<problem>/<version>/<submission time>_<user>_eval<n>`.
- `request_id`: the submission in the requests dataset.
- `design_sha256`: the design, stored in the requests dataset at
  `designs/<problem>/<design_sha256>.json`.
- `score`, `objective`, `minimize_objective`, `feasibility`: the scores.
  For multi-design problems, `objectives` and `feasibilities` hold them per
  design.
- `evaluator_version`: the constellaration version the result was scored with.
- `resubmitted_from`: set when a backfill re-ran an older submission.
- `mirrored_from_repo`, `mirrored_from_revision`, `mirrored_from_filename`:
  the source of a result copied in from another dataset; empty otherwise.
