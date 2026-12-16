import json

import evaluation
import pytest
from evaluation import check_submission, evaluate_problem, load_designs

from constellaration import initial_guess, problems
from constellaration.geometry import surface_rz_fourier

BOUNDARY = {
    "r_cos": [[0.0, 1.0, 0.1]],
    "z_sin": [[0.0, 0.0, 0.1]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}
VACUUM = {"boundary": BOUNDARY}
FINITE = {"boundary": BOUNDARY, "pressure": {"axis_pressure": 1e4}}


def _raw(value) -> str:
    return json.dumps(value)


@pytest.mark.parametrize("problem_type", ["geometrical", "simple_to_build"])
def test_vacuum_design_accepted_for_boundary_problems(problem_type):
    (design,) = check_submission(problem_type, _raw(VACUUM))
    assert design.pressure is None


def test_mhd_stable_accepts_a_list_of_designs():
    assert len(check_submission("mhd_stable", _raw([VACUUM, VACUUM]))) == 2


@pytest.mark.parametrize("problem_type", ["max_beta", "simple_to_build_finite_beta"])
def test_finite_beta_design_accepted(problem_type):
    (design,) = check_submission(problem_type, _raw(FINITE))
    assert design.pressure is not None


def test_unknown_problem_type_rejected():
    with pytest.raises(ValueError, match="^Unknown problem type: nope"):
        load_designs("nope", _raw(VACUUM))


def test_bad_json_rejected():
    with pytest.raises(ValueError, match="^Not a valid Design"):
        load_designs("geometrical", "{")


def test_invalid_design_rejected():
    with pytest.raises(ValueError, match="^Not a valid Design"):
        load_designs("geometrical", _raw({"boundary": {}}))


def test_list_for_single_design_problem_rejected():
    with pytest.raises(ValueError, match="^geometrical takes one Design object"):
        load_designs("geometrical", _raw([VACUUM]))


@pytest.mark.parametrize("value", [VACUUM, []])
def test_mhd_stable_needs_a_non_empty_list(value):
    with pytest.raises(ValueError, match="^mhd_stable takes a non-empty JSON list"):
        load_designs("mhd_stable", _raw(value))


@pytest.mark.parametrize("design", [VACUUM, {"boundary": BOUNDARY, "pressure": None}])
def test_finite_beta_without_pressure_rejected(design):
    with pytest.raises(ValueError, match="^max_beta requires a pressure profile"):
        check_submission("max_beta", _raw(design))


def test_boundary_problem_with_pressure_rejected():
    with pytest.raises(
        ValueError, match="^simple_to_build evaluates the boundary only"
    ):
        check_submission("simple_to_build", _raw(FINITE))


def test_mhd_stable_with_pressure_rejected():
    with pytest.raises(ValueError, match="^mhd_stable evaluates the boundary only"):
        check_submission("mhd_stable", _raw([VACUUM, FINITE]))


class _Echo:
    """Stands in for a problem class: `evaluate` returns what it was given."""

    def evaluate(self, value):
        return value


@pytest.fixture
def echo_problems(monkeypatch):
    for name in [
        "GeometricalProblem",
        "SimpleToBuildQIStellarator",
        "MHDStableQIStellarator",
        "MaximumBetaQIStellarator",
        "SimpleToBuildFiniteBetaQIStellarator",
    ]:
        monkeypatch.setattr(evaluation.problems, name, _Echo)


def _record(tmp_path, value) -> str:
    path = tmp_path / "submission.json"
    path.write_text(json.dumps({"design_json": json.dumps(value)}))
    return str(path)


@pytest.mark.usefixtures("echo_problems")
@pytest.mark.parametrize("problem_type", ["geometrical", "simple_to_build"])
def test_boundary_problems_receive_the_boundary(tmp_path, problem_type):
    received = evaluate_problem(problem_type, _record(tmp_path, VACUUM))
    assert isinstance(received, surface_rz_fourier.SurfaceRZFourier)


@pytest.mark.usefixtures("echo_problems")
def test_mhd_stable_receives_the_boundaries(tmp_path):
    received = evaluate_problem("mhd_stable", _record(tmp_path, [VACUUM, VACUUM]))
    assert isinstance(received, list)
    assert len(received) == 2
    assert all(isinstance(b, surface_rz_fourier.SurfaceRZFourier) for b in received)


@pytest.mark.usefixtures("echo_problems")
@pytest.mark.parametrize("problem_type", ["max_beta", "simple_to_build_finite_beta"])
def test_finite_beta_problems_receive_the_design(tmp_path, problem_type):
    received = evaluate_problem(problem_type, _record(tmp_path, FINITE))
    assert isinstance(received, problems.Design)
    assert received.pressure is not None


@pytest.mark.slow
def test_geometrical_vacuum_design_real_forward_model(tmp_path):
    boundary = initial_guess.generate_rotating_ellipse(
        aspect_ratio=8.0, elongation=1.5, rotational_transform=0.4, n_field_periods=3
    )
    design = {"boundary": json.loads(boundary.model_dump_json())}
    result = evaluate_problem("geometrical", _record(tmp_path, design))
    assert isinstance(result, problems.EvaluationSingleObjective)
    assert 0.0 <= result.score <= 1.0


def test_mhd_stable_accepts_twenty_designs():
    assert len(load_designs("mhd_stable", _raw([VACUUM] * 20))) == 20


def test_mhd_stable_rejects_more_than_twenty_designs():
    with pytest.raises(
        ValueError, match="^mhd_stable takes at most 20 Designs, got 21"
    ):
        load_designs("mhd_stable", _raw([VACUUM] * 21))
