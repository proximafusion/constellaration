"""Parse, check and score submissions. Every submission is a Design."""

import json
import logging
import time

import pydantic
from about import (
    FINITE_BETA_PROBLEMS,
    MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS,
    MULTI_DESIGN_PROBLEMS,
    PROBLEM_TYPES,
)

from constellaration import problems
from constellaration.geometry import surface_rz_fourier

logger = logging.getLogger(__name__)


def _parse_design(value) -> problems.Design:
    try:
        return problems.Design.model_validate(value)
    except pydantic.ValidationError as e:
        first = str(e).splitlines()[0]
        raise ValueError(f"Not a valid Design: {first}") from e


def load_designs(problem_type: str, raw: str) -> list[problems.Design]:
    """The Designs in a submission: one, or a non-empty list for mhd_stable.

    An over-long list is accepted; `subsample_designs` cuts it down before it
    is scored.
    """
    if problem_type not in PROBLEM_TYPES:
        raise ValueError(f"Unknown problem type: {problem_type}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Not a valid Design: {e}") from e
    if problem_type in MULTI_DESIGN_PROBLEMS:
        if not isinstance(value, list) or not value:
            raise ValueError(f"{problem_type} takes a non-empty JSON list of Designs")
        return [_parse_design(v) for v in value]
    if isinstance(value, list):
        raise ValueError(f"{problem_type} takes one Design object, not a list")
    return [_parse_design(value)]


def sample_by_aspect_ratio(
    values: list,
    aspect_ratios: list[float],
    n: int = MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS,
) -> list:
    """`n` of `values`, spread linearly over the range of their aspect ratios.

    Values are ordered by aspect ratio; for each of `n` evenly spaced target
    aspect ratios from the smallest to the largest, the closest value not yet
    taken is picked. Returned in aspect-ratio order.
    """
    if len(values) <= n:
        return list(values)
    order = sorted(range(len(values)), key=lambda i: aspect_ratios[i])
    ratios = [aspect_ratios[i] for i in order]
    low, high = ratios[0], ratios[-1]
    targets = [low + (high - low) * k / (n - 1) for k in range(n)] if n > 1 else [low]
    taken: set[int] = set()
    for target in targets:
        best = min(
            (j for j in range(len(order)) if j not in taken),
            key=lambda j: (abs(ratios[j] - target), j),
        )
        taken.add(best)
    return [values[order[j]] for j in sorted(taken)]


def subsample_designs(
    problem_type: str, raw: str, n: int = MAX_NUMBER_OF_MULTI_DESIGN_DESIGNS
) -> str:
    """`raw`, cut to `n` Designs sampled by aspect ratio if longer.

    Anything that isn't an over-long multi-design list is returned unchanged,
    so `load_designs` reports its errors as usual.
    """
    if problem_type not in MULTI_DESIGN_PROBLEMS:
        return raw
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return raw
    if not isinstance(value, list) or len(value) <= n:
        return raw
    ratios = [
        surface_rz_fourier.compute_aspect_ratio(_parse_design(v).boundary)
        for v in value
    ]
    logger.info(
        "Sampling %d of %d %s Designs by aspect ratio",
        n,
        len(value),
        problem_type,
    )
    return json.dumps(sample_by_aspect_ratio(value, ratios))


def check_submission(problem_type: str, raw: str) -> list[problems.Design]:
    """`load_designs`, then check that pressure is given only where it's scored."""
    designs = load_designs(problem_type, raw)
    if problem_type in FINITE_BETA_PROBLEMS:
        if any(d.pressure is None for d in designs):
            raise ValueError(f"{problem_type} requires a pressure profile")
    elif any(d.pressure is not None for d in designs):
        raise ValueError(f"{problem_type} evaluates the boundary only; remove pressure")
    return designs


def evaluate_problem(
    problem_type: str, design_json: str
) -> problems.EvaluationSingleObjective | problems.EvaluationMultiObjective:
    """Score the submitted `design_json` on `problem_type`.

    An over-long `mhd_stable` list is first sampled by aspect ratio.
    """
    designs = check_submission(
        problem_type, subsample_designs(problem_type, design_json)
    )
    design = designs[0]

    logger.info("Evaluating %s (%d designs)", problem_type, len(designs))
    started = time.monotonic()
    match problem_type:
        case "geometrical":
            result = problems.GeometricalProblem().evaluate(design.boundary)
        case "simple_to_build":
            result = problems.SimpleToBuildQIStellarator().evaluate(design.boundary)
        case "mhd_stable":
            result = problems.MHDStableQIStellarator().evaluate(
                [d.boundary for d in designs]
            )
        case "max_beta":
            result = problems.MaximumBetaQIStellarator().evaluate(design)
        case "simple_to_build_finite_beta":
            result = problems.SimpleToBuildFiniteBetaQIStellarator().evaluate(design)
        case _:
            raise ValueError(f"Unknown problem type: {problem_type}")
    logger.info("Evaluated %s in %.1fs", problem_type, time.monotonic() - started)
    return result
