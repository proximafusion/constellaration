---
license: mit
pretty_name: ConStellaration Bench V2 Requests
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

# ConStellaration Bench V2 Requests

This file is the dataset's README: the sync workflow uploads it as the root
`README.md` of the dataset. Edit it here, not on the Hub.

The submission queue of the
[ConStellaration leaderboard](https://huggingface.co/spaces/proxima-fusion/constellaration-bench-v2).
There is one row per submission, in one Parquet file per problem
(`<problem>.parquet`), and each file is a config in the dataset viewer.
`status` tracks a submission from the queue to its result.

Designs are stored once each, by hash, at
`designs/<problem>/<design_sha256>.json`. They are left out of the viewer.
