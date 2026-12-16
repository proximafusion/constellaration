"""The columns of the requests and results datasets."""

import pyarrow as pa

REQUEST_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("submission_time", pa.string()),
        ("problem_type", pa.string()),
        ("user", pa.string()),
        ("constellaration_version", pa.string()),
        ("design_json", pa.string()),
        ("design_sha256", pa.string()),
        ("status", pa.string()),
        ("promoted_at", pa.string()),
        ("started_at", pa.string()),
        ("finished_at", pa.string()),
        ("error", pa.string()),
        ("evaluation", pa.int64()),
        ("worker_id", pa.string()),
        ("claim_id", pa.string()),
        ("resubmitted_from", pa.string()),
    ]
)

OBJECTIVE = pa.struct([("value", pa.float64()), ("minimize", pa.bool_())])

RESULT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("request_id", pa.string()),
        ("submission_time", pa.string()),
        ("problem_type", pa.string()),
        ("user", pa.string()),
        ("constellaration_version", pa.string()),
        ("design_json", pa.string()),
        ("evaluation", pa.int64()),
        ("resubmitted_from", pa.string()),
        ("objective", pa.float64()),
        ("minimize_objective", pa.bool_()),
        ("feasibility", pa.float64()),
        ("score", pa.float64()),
        ("evaluator_version", pa.string()),
        # Per design, per objective; empty for single-objective problems.
        ("objectives", pa.list_(pa.list_(OBJECTIVE))),
        # Per design; empty for single-objective problems.
        ("feasibilities", pa.list_(pa.float64())),
        ("mirrored_from_repo", pa.string()),
        ("mirrored_from_revision", pa.string()),
        ("mirrored_from_filename", pa.string()),
    ]
)
