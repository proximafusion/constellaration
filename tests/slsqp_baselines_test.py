"""Check the SLSQP examples and their saved leaderboard submissions."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pydantic
import pytest

from constellaration import forward_model, problems
from constellaration.optimization import slsqp_runner
from optimization_examples.v2 import (
    launch_slsqp_geometric_problem,
    launch_slsqp_maximum_beta_stellarator,
    launch_slsqp_mhd_stable_stellarator,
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


def test_mhd_stable_launcher(mock_slsqp, tmp_path):
    launcher = launch_slsqp_mhd_stable_stellarator
    output = tmp_path / "candidates.json"
    launcher.main(output)

    designs = pydantic.TypeAdapter(list[problems.Design]).validate_json(
        output.read_bytes()
    )
    assert len(designs) == len(launcher.SEARCHES) == 17
    assert all(d.pressure is None for d in designs)
    metrics = forward_model.ConstellarationMetrics.model_construct(
        aspect_ratio=10.5,
        edge_rotational_transform_over_n_field_periods=0.23,
        qi_dudt=8e-6,
        edge_magnetic_mirror_ratio=0.249,
        flux_compression_in_regions_of_bad_curvature=0.88,
        vacuum_well=0.001,
        minimum_normalized_magnetic_gradient_scale_length=9.0,
    )
    for search, design, call in zip(
        launcher.SEARCHES, designs, mock_slsqp.call_args_list, strict=True
    ):
        _, config, constraints = call.args
        assert design.boundary.n_field_periods == search.ellipse.n_field_periods
        assert config.optimizer_settings.options["maxiter"] == search.maxiter
        assert (
            config.forward_model_settings.qi_distance_settings.well_modes
            == search.well_modes
        )
        assert config.spectral_width_weight == search.width_weight
        baseline = problems.MHDStableQIStellarator(aspect_ratio_upper_bound=search.cap)
        objective, residuals = baseline.alm_objective_constraints(metrics)
        value, tightened = constraints(metrics)
        assert value == objective
        np.testing.assert_allclose(
            tightened - residuals,
            [0, 0, 0, search.mirror_margin, 0, 0],
            atol=1e-14,
            rtol=0,
        )

    mock_slsqp.reset_mock()
    launcher.main(output, index=1)
    mock_slsqp.assert_called_once()
    member = pydantic.TypeAdapter(list[problems.Design]).validate_json(
        output.read_bytes()
    )
    assert len(member) == 1
    assert member[0].model_dump_json() == designs[1].model_dump_json()


@pytest.mark.slow
def test_mhd_stable_baseline():
    designs = pydantic.TypeAdapter(list[problems.Design]).validate_json(
        (BASELINES / "mhd_stable.json").read_bytes()
    )
    result = problems.MHDStableQIStellarator().evaluate([d.boundary for d in designs])
    assert len(result.feasibility) == len(launch_slsqp_mhd_stable_stellarator.SEARCHES)
    lengths = [length for (length, _), _ in result.objectives]
    aspect_ratios = [aspect for _, (aspect, _) in result.objectives]
    assert np.all(np.diff(lengths) > 0)
    widths = np.diff([*aspect_ratios, 20.0])
    assert np.all(widths > 0)
    # The scorer drops infeasible entries. Every listed design must contribute.
    full_area = widths @ (np.array(lengths) + 1.0)
    assert result.score == pytest.approx(full_area, rel=1e-12)
    assert result.score == pytest.approx(216.38834473, rel=1e-5)
