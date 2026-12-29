"""Check the SLSQP examples and their saved leaderboard submissions."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from constellaration import problems
from constellaration.optimization import slsqp_runner
from optimization_examples.v2 import (
    launch_slsqp_geometric_problem,
    launch_slsqp_maximum_beta_stellarator,
    launch_slsqp_simple_to_build_stellarator,
)

BASELINES = Path(__file__).parents[1] / "optimization_examples" / "v2" / "baselines"


@pytest.fixture
def mock_slsqp(monkeypatch):
    run = Mock(side_effect=lambda initial, *_: (initial, None))
    monkeypatch.setattr(slsqp_runner, "run", run)
    return run


def test_max_beta_launcher(mock_slsqp, tmp_path):
    output = tmp_path / "candidate.json"
    launch_slsqp_maximum_beta_stellarator.main(output)

    initial, config, objective = mock_slsqp.call_args.args
    assert isinstance(objective.__self__, problems.MaximumBetaQIStellarator)
    assert initial.boundary.n_field_periods == 5
    assert initial.pressure.axis_pressure == 12164
    assert config.optimizer_settings.options["maxiter"] == 121
    grid = config.forward_model_settings.vmec_settings
    assert grid.force_balance_mercier
    assert grid.multigrid_steps[-1].force_tolerance == 1e-14
    assert (
        problems.Design.model_validate_json(output.read_text()).pressure
        == initial.pressure
    )


@pytest.mark.slow
def test_max_beta_baseline():
    design = problems.Design.model_validate_json(
        (BASELINES / "max_beta.json").read_text()
    )
    result = problems.MaximumBetaQIStellarator().evaluate(design)
    assert result.feasibility == 0.0
    assert result.score == pytest.approx(0.13166938, rel=1e-5)


def test_geometrical_launcher(mock_slsqp, tmp_path):
    output = tmp_path / "candidate.json"
    launch_slsqp_geometric_problem.main(output)

    initial, config, objective = mock_slsqp.call_args.args
    assert isinstance(objective.__self__, problems.GeometricalProblem)
    assert initial.boundary.n_field_periods == 3
    assert config.max_poloidal_mode == config.max_toroidal_mode == 6
    design = problems.Design.model_validate_json(output.read_text())
    assert design.pressure is None


@pytest.mark.slow
def test_geometrical_baseline():
    design = problems.Design.model_validate_json(
        (BASELINES / "geometrical.json").read_text()
    )
    result = problems.GeometricalProblem().evaluate(design.boundary)
    assert result.feasibility == 0.0
    assert result.score == pytest.approx(0.98148415, rel=1e-5)


def test_simple_to_build_launcher(mock_slsqp, tmp_path):
    output = tmp_path / "candidate.json"
    launch_slsqp_simple_to_build_stellarator.main(output)

    initial, config, objective = mock_slsqp.call_args.args
    assert isinstance(objective.__self__, problems.SimpleToBuildQIStellarator)
    assert initial.boundary.n_field_periods == 3
    assert config.optimizer_settings.options["maxiter"] == 65
    grid = config.forward_model_settings.vmec_settings
    assert grid.n_poloidal_modes == config.max_poloidal_mode + 1
    assert grid.max_toroidal_mode == config.max_toroidal_mode
    assert problems.Design.model_validate_json(output.read_text()).pressure is None


@pytest.mark.slow
def test_simple_to_build_baseline():
    design = problems.Design.model_validate_json(
        (BASELINES / "simple_to_build.json").read_text()
    )
    result = problems.SimpleToBuildQIStellarator().evaluate(design.boundary)
    assert result.score == pytest.approx(0.62734484, rel=1e-5)
