"""
Pressure Vessel Manufacturing Cost Optimization using the reusable FPA engine.

Author: Farid Rashidi
Attribution:
- Benchmark equations: 4-variable cylindrical pressure vessel (Sandgren, 1990;
  Kannan & Kramer, 1994).
- Individual engineering implementation: Mixed-integer ASME plate-gauge repair
  (1/16 in increments for shell/head thicknesses), continuous-relaxation
  comparison, and direct constraint-margin verification.

Benchmark Length-Bound Note (g4: L <= 240 vs. default max_length = 200.0):
- The classical Sandgren / Kannan-Kramer formulation defines the inequality
  constraint g4(x) = L - 240 <= 0 alongside the stricter box bound 10 <= L <= 200,
  which makes g4 redundant by construction.
- Several later metaheuristic papers relax the box upper bound to L <= 240 so g4
  can become active. For the discrete ASME problem the optimum lies at L* ~= 176.64
  (interior to both bounds), whereas for the continuous relaxation L hits whichever
  upper limit is active (cost ~= 5885.3 at L = 200 vs. lower cost at L = 240).
- Both g4 and the configurable `max_length` parameter are retained explicitly so
  reviewers can reproduce either literature convention without editing constraints.
"""

from dataclasses import dataclass
import math
import matplotlib.pyplot as plt
import numpy as np

from fpa_solver import FPAConfig, FPAResult, OptimizationProblem, solve_fpa


THICKNESS_STEP = 0.0625  # 1/16 inch standard rolled steel plate increment
VAR_NAMES = (
    "d1 (shell thickness)",
    "d2 (head thickness)",
    "r  (inner radius)",
    "L  (cylinder length)",
)
CONSTRAINT_NAMES = (
    "g1: shell thickness (-d1 + 0.0193*r <= 0)",
    "g2: head thickness  (-d2 + 0.00954*r <= 0)",
    "g3: min volume      (-pi*r^2*L - 4/3*pi*r^3 + 1,296,000 <= 0)",
    "g4: max length      (L - 240 <= 0)",
)


@dataclass
class VesselResult:
    mode: str
    solver_result: FPAResult
    constraint_margins: np.ndarray


def vessel_cost(x: np.ndarray) -> float:
    """Manufacturing cost objective (material, forming, and welding)."""
    d1, d2, r, length = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    return (
        0.6224 * d1 * r * length
        + 1.7781 * d2 * (r ** 2)
        + 3.1661 * (d1 ** 2) * length
        + 19.84 * (d1 ** 2) * r
    )


def constraint_residuals(x: np.ndarray) -> np.ndarray:
    """Inequality residuals g(x); feasible designs satisfy g(x) <= 0."""
    d1, d2, r, length = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    return np.array(
        [
            -d1 + 0.0193 * r,
            -d2 + 0.00954 * r,
            -math.pi * (r ** 2) * length - (4.0 / 3.0) * math.pi * (r ** 3) + 1_296_000.0,
            length - 240.0,
        ],
        dtype=float,
    )


def is_vessel_feasible(x: np.ndarray) -> bool:
    """Fast short-circuit check for all structural and volume inequalities."""
    d1, d2, r, length = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    if -d1 + 0.0193 * r > 0.0:
        return False
    if -d2 + 0.00954 * r > 0.0:
        return False
    if -math.pi * (r ** 2) * length - (4.0 / 3.0) * math.pi * (r ** 3) + 1_296_000.0 > 0.0:
        return False
    return length <= 240.0


def snap_discrete_thicknesses(x: np.ndarray, step: float = THICKNESS_STEP) -> np.ndarray:
    """Project d1 and d2 onto standard rolled-steel plate gauges (k * 0.0625 in)."""
    repaired = x.copy()
    repaired[0] = round(float(repaired[0]) / step) * step
    repaired[1] = round(float(repaired[1]) / step) * step
    return repaired


def solve_pressure_vessel(
    fpa_cfg: FPAConfig,
    discrete_thickness: bool = True,
    max_length: float = 200.0,
) -> VesselResult:
    """
    Minimize pressure-vessel manufacturing cost.

    Parameters
    ----------
    fpa_cfg : FPAConfig
        Solver configuration.
    discrete_thickness : bool, default=True
        If True, enforces ASME 1/16-inch rolled-steel plate gauges on d1 and d2.
        If False, solves the continuous relaxation benchmark.
    max_length : float, default=200.0
        Box upper bound on cylinder length L. Defaults to 200.0 to match the
        Sandgren / Kannan-Kramer benchmark; pass 240.0 to test the relaxed
        literature variant (g4 still enforces L <= 240.0 regardless).
    """
    if max_length < 10.0:
        raise ValueError(f"max_length must be >= 10.0; got {max_length}.")

    lb = np.array([THICKNESS_STEP, THICKNESS_STEP, 10.0, 10.0], dtype=float)
    ub = np.array([99 * THICKNESS_STEP, 99 * THICKNESS_STEP, 200.0, max_length], dtype=float)

    problem = OptimizationProblem(
        lower_bounds=lb,
        upper_bounds=ub,
        objective=vessel_cost,
        is_feasible=is_vessel_feasible,
        repair=snap_discrete_thicknesses if discrete_thickness else None,
    )

    res = solve_fpa(problem, fpa_cfg)
    mode = (
        f"Mixed-Integer ASME 1/16-in (L_ub={max_length:g})"
        if discrete_thickness
        else f"Continuous Relaxation (L_ub={max_length:g})"
    )
    return VesselResult(
        mode=mode,
        solver_result=res,
        constraint_margins=constraint_residuals(res.best_x),
    )


def print_vessel_report(result: VesselResult, show_gauges: bool = False) -> None:
    sr = result.solver_result
    print(f"\n=== {result.mode} ===")
    print(f"Iterations run : {sr.iterations_run}")
    print(f"Minimum cost   : {sr.best_cost:.4f}")

    for idx, (name, val) in enumerate(zip(VAR_NAMES, sr.best_x)):
        if show_gauges and idx < 2:
            gauge = round(val / THICKNESS_STEP)
            print(f"  {name:<22s} = {val:.4f} in  ({gauge} x 1/16 in)")
        else:
            print(f"  {name:<22s} = {val:.4f} in")

    print("Constraint verification (all must be <= 0):")
    for name, residual in zip(CONSTRAINT_NAMES, result.constraint_margins):
        status = "OK" if residual <= 1e-9 else "VIOLATED"
        print(f"  [{status}] {name:<60s} -> {residual:+.4e}")


def check_naive_rounding(continuous_x: np.ndarray) -> None:
    """Demonstrate why rounding a continuous optimum post hoc is unsafe."""
    rounded = snap_discrete_thicknesses(continuous_x)
    margins = constraint_residuals(rounded)
    feasible = bool(np.all(margins <= 1e-9))
    print("\n=== Diagnostic: Naive Nearest-Gauge Rounding of Continuous Optimum ===")
    print(f"Rounded x      : {np.round(rounded, 4)}")
    print(f"Feasible?      : {feasible} (g1={margins[0]:+.4e}, g2={margins[1]:+.4e})")


def plot_comparison(discrete_res: VesselResult, continuous_res: VesselResult) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(
        discrete_res.solver_result.convergence,
        color="navy",
        linewidth=1.8,
        label=f"{discrete_res.mode} (cost={discrete_res.solver_result.best_cost:.1f})",
    )
    ax.plot(
        continuous_res.solver_result.convergence,
        color="darkorange",
        linestyle="--",
        linewidth=1.8,
        label=f"{continuous_res.mode} (cost={continuous_res.solver_result.best_cost:.1f})",
    )
    ax.set_xlabel("Iteration", fontweight="bold")
    ax.set_ylabel("Best Manufacturing Cost", fontweight="bold")
    ax.set_title("Pressure Vessel Optimization: Discrete vs. Continuous FPA", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    cfg = FPAConfig(
        pop_size=50,
        max_iter=6500,
        switch_prob=0.8,
        seed=42,
    )

    discrete_res = solve_pressure_vessel(cfg, discrete_thickness=True)
    continuous_res = solve_pressure_vessel(cfg, discrete_thickness=False)

    print_vessel_report(discrete_res, show_gauges=True)
    print_vessel_report(continuous_res, show_gauges=False)
    check_naive_rounding(continuous_res.solver_result.best_x)

    plot_comparison(discrete_res, continuous_res)
