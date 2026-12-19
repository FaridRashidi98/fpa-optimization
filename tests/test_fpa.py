import numpy as np
import pytest

from fpa_solver import FPAConfig, OptimizationProblem, solve_fpa
from path_planning import (
    NavigationEnv,
    min_path_clearance,
    plan_robot_path,
    segment_clears_obstacles,
    smooth_path_safely,
)
from pressure_vessel import (
    THICKNESS_STEP,
    constraint_residuals,
    is_vessel_feasible,
    snap_discrete_thicknesses,
    solve_pressure_vessel,
)


# ---------------------------------------------------------------------------
# 1. Core Solver Edge-Case Guards
# ---------------------------------------------------------------------------

def _sphere_problem(**overrides) -> OptimizationProblem:
    defaults = dict(
        lower_bounds=np.array([-5.0, -5.0]),
        upper_bounds=np.array([5.0, 5.0]),
        objective=lambda x: float(np.dot(x, x)),
    )
    defaults.update(overrides)
    return OptimizationProblem(**defaults)


@pytest.mark.parametrize("bad_pop_size", [0, 1, -3])
def test_solve_fpa_rejects_pop_size_under_two(bad_pop_size):
    with pytest.raises(ValueError, match="pop_size"):
        solve_fpa(_sphere_problem(), FPAConfig(pop_size=bad_pop_size, max_iter=10))


@pytest.mark.parametrize("bad_beta", [0.0, -0.5, 2.0, 2.5])
def test_solve_fpa_rejects_invalid_levy_beta(bad_beta):
    with pytest.raises(ValueError, match="levy_beta"):
        solve_fpa(_sphere_problem(), FPAConfig(pop_size=5, max_iter=10, levy_beta=bad_beta))


def test_solve_fpa_rejects_inverted_bounds():
    problem = _sphere_problem(
        lower_bounds=np.array([2.0, 0.0]),
        upper_bounds=np.array([1.0, 5.0]),
    )
    with pytest.raises(ValueError, match="lower_bounds"):
        solve_fpa(problem, FPAConfig(pop_size=5, max_iter=10))


def test_custom_init_population_rejects_out_of_bounds():
    def bad_init(_rng, pop_size):
        pts = np.zeros((pop_size, 2))
        pts[0] = [6.0, 0.0]  # Exceeds upper_bound=5.0
        return pts

    problem = _sphere_problem(init_population=bad_init)
    with pytest.raises(ValueError, match="outside"):
        solve_fpa(problem, FPAConfig(pop_size=5, max_iter=10))


def test_custom_init_population_rejects_infeasible_start():
    def bad_init(_rng, pop_size):
        pts = np.full((pop_size, 2), 2.0)
        pts[2] = [0.0, 0.0]  # Violates x[0] >= 1.0
        return pts

    problem = _sphere_problem(
        is_feasible=lambda x: float(x[0]) >= 1.0,
        init_population=bad_init,
    )
    with pytest.raises(ValueError, match="violates problem.is_feasible"):
        solve_fpa(problem, FPAConfig(pop_size=5, max_iter=10))


def test_custom_init_population_rejects_wrong_shape():
    problem = _sphere_problem(init_population=lambda _rng, n: np.zeros((n, 3)))
    with pytest.raises(ValueError, match="shape"):
        solve_fpa(problem, FPAConfig(pop_size=5, max_iter=10))


def test_solve_fpa_converges_on_convex_sphere():
    res = solve_fpa(
        _sphere_problem(),
        FPAConfig(pop_size=20, max_iter=400, switch_prob=0.8, seed=7),
    )
    assert res.best_cost < 1e-3
    assert np.allclose(res.best_x, [0.0, 0.0], atol=0.05)


# ---------------------------------------------------------------------------
# 2. Path-Planning Physical Safety Invariants
# ---------------------------------------------------------------------------

def test_swept_segment_check_catches_corner_cutting():
    obstacle = np.array([[5.0, 5.0]])
    clearance = 0.6

    # Both endpoints sit outside clearance (distance 1.0 > 0.6), but the segment
    # passes right through the obstacle center (5, 5).
    p1 = np.array([4.0, 5.0])
    p2 = np.array([6.0, 5.0])
    assert np.linalg.norm(p1 - obstacle[0]) > clearance
    assert np.linalg.norm(p2 - obstacle[0]) > clearance
    assert not segment_clears_obstacles(p1, p2, obstacle, clearance)

    # A chord safely above the clearance disk must pass.
    assert segment_clears_obstacles(
        np.array([4.0, 5.7]), np.array([6.0, 5.7]), obstacle, clearance
    )


def test_safe_smoothing_preserves_clearance_where_naive_averaging_fails():
    obstacle = np.array([[2.0, 2.0]])
    clearance = 0.6

    # Sharp 90-degree detour around (2, 2): every raw segment clears 0.6,
    # while the midpoint of (1.3, 2.0) and (2.0, 2.7) is (1.65, 2.35), whose
    # distance to (2, 2) is sqrt(0.35^2 + 0.35^2) ~= 0.495 < 0.6.
    sharp_detour = np.array(
        [
            [1.3, 1.3],
            [1.3, 2.0],
            [1.3, 2.7],
            [2.0, 2.7],
            [2.7, 2.7],
        ],
        dtype=float,
    )
    assert min_path_clearance(sharp_detour, obstacle) >= clearance

    naive_mid = 0.5 * (sharp_detour[1] + sharp_detour[3])
    assert np.linalg.norm(naive_mid - obstacle[0]) < clearance

    smoothed = smooth_path_safely(sharp_detour, obstacle, clearance, passes=15, alpha=0.5)
    assert min_path_clearance(smoothed, obstacle) >= clearance - 1e-12


def test_end_to_end_robot_path_avoids_forced_obstacle():
    env = NavigationEnv(
        start=np.array([0.0, 0.0]),
        goal=np.array([4.0, 4.0]),
        lower_bound=0.0,
        upper_bound=4.0,
        obstacles=np.array([[2.0, 2.0]]),
        obstacle_radius=0.4,
        clearance_radius=0.6,
        max_step_size=0.5,
    )
    cfg = FPAConfig(pop_size=20, max_iter=3000, switch_prob=0.2, target_cost=1e-2, seed=42)
    plan = plan_robot_path(env, cfg)

    assert plan.reached_goal
    assert plan.min_clearance >= env.clearance_radius - 1e-9
    assert np.allclose(plan.smoothed_path[0], env.start)
    assert np.allclose(plan.smoothed_path[-1], env.goal)


# ---------------------------------------------------------------------------
# 3. Pressure-Vessel ASME Mixed-Integer & Constraint Invariants
# ---------------------------------------------------------------------------

def test_naive_rounding_of_continuous_benchmark_violates_constraints():
    # Continuous optimum at L_ub=200 (cost ~= 5885.3) placed cleanly on the
    # feasible side of the active constraints g1, g2, g3.
    r = 40.319619
    continuous_opt = np.array([0.0193 * r, 0.00954 * r, r, 200.0])
    assert is_vessel_feasible(continuous_opt)

    rounded = snap_discrete_thicknesses(continuous_opt)
    assert not is_vessel_feasible(rounded)
    margins = constraint_residuals(rounded)
    assert margins[0] > 0.0 or margins[1] > 0.0



def test_discrete_asme_solution_stays_feasible_and_on_gauge_grid():
    cfg = FPAConfig(pop_size=40, max_iter=1200, switch_prob=0.8, seed=42)
    res = solve_pressure_vessel(cfg, discrete_thickness=True, max_length=200.0)
    x = res.solver_result.best_x

    assert is_vessel_feasible(x)
    assert np.all(res.constraint_margins <= 1e-9)

    # d1 and d2 must be exact integer multiples of 1/16 inch
    for thickness in x[:2]:
        ratio = thickness / THICKNESS_STEP
        assert np.isclose(ratio, round(ratio), atol=1e-12)

    assert res.solver_result.best_cost < 6500.0


def test_g4_enforces_240_limit_even_when_box_bound_exceeds_it():
    cfg = FPAConfig(pop_size=30, max_iter=300, switch_prob=0.8, seed=11)
    res = solve_pressure_vessel(cfg, discrete_thickness=False, max_length=300.0)
    assert res.solver_result.best_x[3] <= 240.0 + 1e-9
    assert np.all(res.constraint_margins <= 1e-9)
