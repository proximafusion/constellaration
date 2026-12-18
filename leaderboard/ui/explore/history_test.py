import pandas as pd
from ui.explore import history, pareto


def _row(id, version, score, user="alice", sha="s", evaluation=1):
    return {
        "id": id,
        "request_id": id,
        "evaluation": evaluation,
        "user": user,
        "problem_type": "geometrical",
        "design_sha256": sha,
        "evaluator_version": version,
        "score": score,
        "feasibility": 0.0,
        "objective": 1.0,
    }


def test_history_is_each_boundary_best_score_per_version_in_version_order():
    frame = pd.DataFrame(
        [
            _row("a", "0.10.0", 0.5),
            _row("b", "0.9.0", 0.3),
            _row("c", "0.10.0", 0.7),  # resubmitted: best per version kept
            _row("d", "0.9.0", 0.9, user="bob"),  # another user's copy
        ]
    )
    points = history.history_points(frame, "geometrical", pareto.SCORE)
    alice = points[points["user"] == "alice"]
    assert alice["version"].tolist() == ["0.9.0", "0.10.0"]
    assert alice["value"].tolist() == [0.3, 0.7]
    assert len(set(points["boundary"].tolist())) == 2
