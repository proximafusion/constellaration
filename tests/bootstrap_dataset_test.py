import numpy as np
import pandas as pd

from constellaration import problems
from constellaration.generative_model import bootstrap_dataset


def test_bootstrap_uses_legacy_goodman_qi():
    problem = problems.SimpleToBuildQIStellarator()
    data = pd.DataFrame(
        {
            "aspect_ratio": 6.0,
            "edge_rotational_transform_over_n_field_periods": -0.3,
            "qi": [1e-5, 1e-4, 1e-3],
            "edge_magnetic_mirror_ratio": 0.1,
            "max_elongation": 3.0,
        }
    )
    residuals = bootstrap_dataset._to_Y_constraints(data, problem)
    np.testing.assert_allclose(residuals[:, 2], [-1, 0, 1])
    np.testing.assert_array_equal(np.all(residuals <= 0, axis=1), [True, True, False])

    data["qi_dudt"] = 1.0
    relaxed = bootstrap_dataset._to_Y_constraints(
        data, problem, log10_goodman_qi_upper_bound=-3.0
    )
    np.testing.assert_allclose(relaxed[:, 2], [-2, -1, 0])
