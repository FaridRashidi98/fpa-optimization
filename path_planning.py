"""
2D Mobile Robot Path Planning using the reusable FPA engine.

Author: Farid Rashidi
Individual engineering contributions:
- Exact line-segment-to-circle clearance verification (eliminates corner-cutting).
- Per-agent connected trail extraction (prevents swarm branch-teleportation).
- Collision-guarded Laplacian path smoothing that preserves segment clearance by
  induction, followed by an explicit post-smoothing safety audit.
"""

from dataclasses import dataclass, field
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from fpa_solver import FPAConfig, FPAResult, OptimizationProblem, solve_fpa


def default_obstacles() -> np.ndarray:
    """3x3 obstacle grid from the 2D navigation benchmark."""
    return np.array(
        [
            [3.0, 3.0], [3.0, 5.0], [3.0, 7.0],
            [5.0, 3.0], [5.0, 5.0], [5.0, 7.0],
            [7.0, 3.0], [7.0, 5.0], [7.0, 7.0],
        ],
        dtype=float,
    )


@dataclass
class NavigationEnv:
    start: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    goal: np.ndarray = field(default_factory=lambda: np.array([10.0, 10.0]))
    lower_bound: float = 0.0
    upper_bound: float = 10.0
    obstacles: np.ndarray = field(default_factory=default_obstacles)
    obstacle_radius: float = 0.4
    clearance_radius: float = 0.6
    init_spread: float = 0.001
    max_step_size: float = 0.5
    smoothing_passes: int = 10
    smoothing_alpha: float = 0.5


@dataclass
class PathPlanResult:
    raw_path: np.ndarray
    smoothed_path: np.ndarray
    reached_goal: bool
    min_clearance: float
    solver_result: FPAResult


# ---------------------------------------------------------------------------
# Geometric Clearance Checks
# ---------------------------------------------------------------------------

def min_segment_clearance(p1: np.ndarray, p2: np.ndarray, obstacles: np.ndarray) -> float:
    """Exact minimum Euclidean distance from line segment p1->p2 to all obstacle centers."""
    seg = p2 - p1
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq == 0.0:
        return float(np.min(np.linalg.norm(obstacles - p1, axis=1)))

    t = np.clip(np.dot(obstacles - p1, seg) / seg_len_sq, 0.0, 1.0)
    closest = p1 + t[:, None] * seg
    dists = np.linalg.norm(obstacles - closest, axis=1)
    return float(np.min(dists))


def segment_clears_obstacles(
    p1: np.ndarray, p2: np.ndarray, obstacles: np.ndarray, clearance: float
) -> bool:
    return min_segment_clearance(p1, p2, obstacles) >= clearance


def min_path_clearance(path: np.ndarray, obstacles: np.ndarray) -> float:
    """Audit the entire polyline and return its tightest clearance margin."""
    if len(path) < 2:
        return float(np.min(np.linalg.norm(obstacles - path[0], axis=1)))
    return min(
        min_segment_clearance(p1, p2, obstacles)
        for p1, p2 in zip(path[:-1], path[1:])
    )


def path_length(path: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


# ---------------------------------------------------------------------------
# Collision-Guarded Smoothing
# ---------------------------------------------------------------------------

def smooth_path_safely(
    path: np.ndarray,
    obstacles: np.ndarray,
    clearance: float,
    passes: int = 10,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Smooth interior waypoints via iterative Laplacian relaxation, accepting each
    shift ONLY if both adjacent segments remain strictly outside `clearance`.
    """
    smoothed = path.copy()
    if len(smoothed) <= 2:
        return smoothed

    for _ in range(passes):
        for k in range(1, len(smoothed) - 1):
            midpoint = 0.5 * (smoothed[k - 1] + smoothed[k + 1])
            candidate = (1.0 - alpha) * smoothed[k] + alpha * midpoint
            if (
                segment_clears_obstacles(smoothed[k - 1], candidate, obstacles, clearance)
                and segment_clears_obstacles(candidate, smoothed[k + 1], obstacles, clearance)
            ):
                smoothed[k] = candidate

    return smoothed


def _validate_env(env: NavigationEnv) -> None:
    if env.clearance_radius < env.obstacle_radius:
        raise ValueError("clearance_radius must be >= obstacle_radius.")
    if env.max_step_size <= 0.0:
        raise ValueError("max_step_size must be positive.")
    for label, pt in (("start", env.start), ("goal", env.goal)):
        if np.any(pt < env.lower_bound) or np.any(pt > env.upper_bound):
            raise ValueError(f"{label} point {pt.tolist()} lies outside workspace bounds.")
        if float(np.min(np.linalg.norm(env.obstacles - pt, axis=1))) < env.clearance_radius:
            raise ValueError(f"{label} point {pt.tolist()} lies inside an obstacle clearance zone.")


# ---------------------------------------------------------------------------
# Planner Setup & Execution
# ---------------------------------------------------------------------------

def plan_robot_path(env: NavigationEnv, fpa_cfg: FPAConfig) -> PathPlanResult:
    """Solve the 2D navigation task and return a verified collision-free trajectory."""
    _validate_env(env)
    trails: list[list[np.ndarray]] = [[] for _ in range(fpa_cfg.pop_size)]

    # Seed slightly along the start->goal direction so points stay inside workspace bounds
    direction = env.goal - env.start
    dir_norm = float(np.linalg.norm(direction))
    unit_dir = direction / dir_norm if dir_norm > 0.0 else np.array([1.0, 0.0])

    def init_near_start(_rng: np.random.Generator, pop_size: int) -> np.ndarray:
        offsets = np.arange(1, pop_size + 1, dtype=float)[:, None] * env.init_spread
        return env.start + offsets * unit_dir

    def accept_step(old_pt: np.ndarray, new_pt: np.ndarray) -> bool:
        if float(np.linalg.norm(new_pt - old_pt)) >= env.max_step_size:
            return False
        return segment_clears_obstacles(old_pt, new_pt, env.obstacles, env.clearance_radius)

    def record_trail(agent_idx: int, pt: np.ndarray, _cost: float) -> None:
        trails[agent_idx].append(pt)

    problem = OptimizationProblem(
        lower_bounds=np.full(2, env.lower_bound, dtype=float),
        upper_bounds=np.full(2, env.upper_bound, dtype=float),
        objective=lambda pt: float(np.linalg.norm(pt - env.goal)),
        is_feasible=lambda pt: float(np.min(np.linalg.norm(env.obstacles - pt, axis=1))) >= env.clearance_radius,
        accept_step=accept_step,
        init_population=init_near_start,
        on_accept=record_trail,
    )

    solver_res = solve_fpa(problem, fpa_cfg)

    # Extract the winning flower's own connected path (no cross-branch jumping)
    winning_trail = np.asarray(trails[solver_res.best_index], dtype=float)
    raw_points = [env.start, *winning_trail]

    # Only connect the final waypoint to the goal if the final segment is collision-free
    reached_goal = False
    if segment_clears_obstacles(raw_points[-1], env.goal, env.obstacles, env.clearance_radius):
        raw_points.append(env.goal)
        reached_goal = True

    raw_path = np.asarray(raw_points, dtype=float)
    smoothed_path = smooth_path_safely(
        raw_path,
        env.obstacles,
        env.clearance_radius,
        passes=env.smoothing_passes,
        alpha=env.smoothing_alpha,
    )

    clearance_audit = min_path_clearance(smoothed_path, env.obstacles)
    if clearance_audit < env.clearance_radius - 1e-9:
        raise RuntimeError(
            f"Safety audit failed: min clearance {clearance_audit:.4f} < {env.clearance_radius:.4f}"
        )

    return PathPlanResult(
        raw_path=raw_path,
        smoothed_path=smoothed_path,
        reached_goal=reached_goal,
        min_clearance=clearance_audit,
        solver_result=solver_res,
    )


def plot_path_plan(env: NavigationEnv, plan: PathPlanResult) -> None:
    fig, (ax_path, ax_conv) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    for idx, center in enumerate(env.obstacles):
        ax_path.add_patch(
            Circle(
                center,
                env.clearance_radius,
                facecolor="none",
                edgecolor="indianred",
                linestyle="--",
                linewidth=0.9,
                alpha=0.65,
                label="Safety clearance" if idx == 0 else None,
            )
        )
        ax_path.add_patch(
            Circle(
                center,
                env.obstacle_radius,
                facecolor="salmon",
                edgecolor="darkred",
                linewidth=1.2,
                label="Obstacle" if idx == 0 else None,
            )
        )

    ax_path.plot(
        plan.raw_path[:, 0],
        plan.raw_path[:, 1],
        color="gray",
        linestyle=":",
        linewidth=1.3,
        label="Raw connected FPA trail",
    )
    ax_path.plot(
        plan.smoothed_path[:, 0],
        plan.smoothed_path[:, 1],
        color="m",
        linewidth=2.0,
        label="Safely smoothed path",
    )
    ax_path.scatter(*env.start, color="tab:blue", s=60, zorder=5, label="Start")
    ax_path.scatter(*env.goal, color="tab:green", marker="^", s=80, zorder=5, label="Goal")

    ax_path.set_xlim(env.lower_bound, env.upper_bound)
    ax_path.set_ylim(env.lower_bound, env.upper_bound)
    ax_path.set_aspect("equal", adjustable="box")
    ax_path.set_xlabel("X", fontweight="bold")
    ax_path.set_ylabel("Y", fontweight="bold")
    ax_path.set_title("2D Robot Path Planning (Segment-Verified FPA)", fontweight="bold")
    ax_path.legend(loc="upper left", fontsize=8.2)
    ax_path.grid(True, linestyle=":", alpha=0.4)

    ax_conv.plot(plan.solver_result.convergence, color="navy", linewidth=1.6)
    ax_conv.set_xlabel("Iteration", fontweight="bold")
    ax_conv.set_ylabel("Distance to Goal", fontweight="bold")
    ax_conv.set_title("Convergence Curve", fontweight="bold")
    ax_conv.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    env = NavigationEnv()
    fpa_cfg = FPAConfig(
        pop_size=20,
        max_iter=15000,
        switch_prob=0.2,
        target_cost=1e-3,
        seed=42,
    )

    plan = plan_robot_path(env, fpa_cfg)
    straight_line = float(np.linalg.norm(env.goal - env.start))

    print(f"Stopped at iteration : {plan.solver_result.iterations_run}")
    print(f"Reached goal cleanly : {plan.reached_goal}")
    print(f"Raw trail waypoints  : {len(plan.raw_path)}")
    print(f"Raw path length      : {path_length(plan.raw_path):.4f}")
    print(f"Smoothed path length : {path_length(plan.smoothed_path):.4f} (straight-line min: {straight_line:.4f})")
    print(f"Min segment clearance: {plan.min_clearance:.4f} (required >= {env.clearance_radius:.4f})")

    plot_path_plan(env, plan)
