import pydantic

import constellaration.optimization.augmented_lagrangian as al
from constellaration import forward_model


class NevergradSettings(pydantic.BaseModel):
    """Settings for using Nevergrad as an oracle within the augmented
    Lagrangian method."""

    budget_initial: int
    """Initial number of function evaluations."""

    budget_increment: int
    """Number of additional evaluations per iteration."""

    budget_max: int
    """Maximum total number of function evaluations."""

    max_time: float | None
    """Maximum time in seconds for optimization, or None for no limit."""

    num_workers: int
    """Number of parallel workers for function evaluations."""

    batch_mode: bool
    """If True, the next call to ngopt.tell() is delayed until all "num_workers"
    parallel function evaluations have completed. If set to False, tell() is called
    as soon as the first evaluation is available.

    WARNING: For reproducibility when num_workers > 1, batch_mode must be set to True.
    """


class LBFGSBSettings(pydantic.BaseModel):
    """Settings for a float64 L-BFGS-B AL subproblem with an exact JAX gradient."""

    maxiter: pydantic.PositiveInt = 20
    maxfun: pydantic.PositiveInt = 50
    gtol: pydantic.PositiveFloat = 1e-6


class AugmentedLagrangianMethodSettings(pydantic.BaseModel):
    """Settings for the augmented Lagrangian optimization method."""

    maxit: int
    """Maximum number of outer iterations for the optimization."""

    penalty_parameters_initial: float
    """Initial value for the penalty parameter used in the augmented
    Lagrangian formulation."""

    bounds_initial: float
    """Initial bound on constraint violations for setting up the trust region."""

    augmented_lagrangian_settings: al.AugmentedLagrangianSettings
    """Settings specific to the internal augmented Lagrangian solver
    (e.g., tolerances, stopping criteria)."""

    oracle_settings: NevergradSettings | LBFGSBSettings
    """Inner optimizer used to solve the bounded AL subproblems."""


class ScipyMinimizeSettings(pydantic.BaseModel):
    """Settings for using SciPy's `minimize` function as an optimization backend."""

    options: dict
    """Dictionary of solver-specific options passed to SciPy's `minimize`."""

    method: str
    """The optimization algorithm to use (e.g., 'COBYQA', 'trust-constr')."""

    bounds_half_width: float | None = pydantic.Field(
        default=None, gt=0, allow_inf_nan=False
    )
    """Symmetric distance from the initial guess in scaled coordinates."""


class OptimizationSettings(pydantic.BaseModel):
    """Top-level configuration for the full optimization procedure."""

    optimizer_settings: AugmentedLagrangianMethodSettings | ScipyMinimizeSettings
    """Settings for the chosen optimization algorithm
    (e.g., augmented Lagrangian or SciPy)."""

    forward_model_settings: forward_model.ConstellarationSettings
    """Settings for the forward model used to evaluate the objective and constraints."""

    max_poloidal_mode: int
    """Maximum poloidal mode number used in the spectral representation."""

    max_toroidal_mode: int
    """Maximum toroidal mode number used in the spectral representation."""

    infinity_norm_spectrum_scaling: float
    """Scaling factor for the spectrum when applying the infinity norm
    in the objective or constraints."""

    spectral_width_weight: float = pydantic.Field(
        default=0.0, ge=0, allow_inf_nan=False
    )
    """Weight on the unnormalized spectral width in the SLSQP search objective."""

    log_axis_pressure_scaling: float = pydantic.Field(
        default=1.0, gt=0, allow_inf_nan=False
    )
    """Scale for log(p0 / Pa) in joint AL optimization. An optimizer step dx
    multiplies axis pressure by exp(log_axis_pressure_scaling * dx)."""

    pressure_gradient_logits_scaling: float = pydantic.Field(
        default=1.0, gt=0, allow_inf_nan=False
    )
    """Scale for each pressure gradient logit in joint AL optimization. An optimizer
    step dx changes a logit by pressure_gradient_logits_scaling * dx."""
