"""Parse, check and score submissions. Every submission is a Design."""

import json
import logging
import time
from pathlib import Path

import pydantic
from about import (
    FINITE_BETA_PROBLEMS,
    MAX_DESIGNS,
    MULTI_DESIGN_PROBLEMS,
    PROBLEM_TYPES,
)

from constellaration import problems

logger = logging.getLogger(__name__)


def _parse_design(value) -> problems.Design:
    try:
        return problems.Design.model_validate(value)
    except pydantic.ValidationError as e:
        first = str(e).splitlines()[0]
        raise ValueError(f"Not a valid Design: {first}") from e


def load_designs(problem_type: str, raw: str) -> list[problems.Design]:
    """The Designs in a submission: one, or 1 to MAX_DESIGNS for mhd_stable."""
    if problem_type not in PROBLEM_TYPES:
        raise ValueError(f"Unknown problem type: {problem_type}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Not a valid Design: {e}") from e
    if problem_type in MULTI_DESIGN_PROBLEMS:
        if not isinstance(value, list) or not value:
            raise ValueError(f"{problem_type} takes a non-empty JSON list of Designs")
        if len(value) > MAX_DESIGNS:
            raise ValueError(
                f"{problem_type} takes at most {MAX_DESIGNS} Designs, got {len(value)}"
            )
        return [_parse_design(v) for v in value]
    if isinstance(value, list):
        raise ValueError(f"{problem_type} takes one Design object, not a list")
    return [_parse_design(value)]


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
    problem_type: str, input_file: str
) -> problems.EvaluationSingleObjective | problems.EvaluationMultiObjective:
    """Score the submission record in `input_file` on `problem_type`."""
    record = json.loads(Path(input_file).read_text())
    designs = check_submission(problem_type, record["design_json"])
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
