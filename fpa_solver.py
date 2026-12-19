"""
Reusable Constrained Flower Pollination Algorithm (FPA) Engine.

Author: Farid Rashidi
Attribution:
- Literature baseline: Flower Pollination Algorithm (Yang, 2012) and Mantegna's
  symmetric alpha-stable Levy flight approximation.
- Individual engineering implementation: Problem-agnostic constrained solver API
  with strict boundary/feasibility validation, step-continuity guards, repair
  hooks for mixed-integer spaces, and per-agent acceptance callbacks.
"""

from dataclasses import dataclass
import math
from typing import Callable, Optional

import numpy as np


@dataclass
class FPAConfig:
    pop_size: int = 30
    max_iter: int = 5000
    switch_prob: float = 0.8          # Global vs. local pollination probability
    decay_scale: float = 2.0          # 'a' in eps = a * exp(-b * it / max_iter)
    decay_rate: float = 0.5           # 'b' in eps = a * exp(-b * it / max_iter)
    levy_beta: float = 1.5
    tol: float = 1e-12
    patience: Optional[int] = None    # Early stop after N stagnant iterations
    target_cost: Optional[float] = None
    seed: Optional[int] = 42


@dataclass
class OptimizationProblem:
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    objective: Callable[[np.ndarray], float]
    is_feasible: Optional[Callable[[np.ndarray], bool]] = None
    accept_step: Optional[Callable[[np.ndarray, np.ndarray], bool]] = None
    repair: Optional[Callable[[np.ndarray], np.ndarray]] = None
    init_population: Optional[Callable[[np.random.Generator, int], np.ndarray]] = None
    on_accept: Optional[Callable[[int, np.ndarray, float], None]] = None


@dataclass
class FPAResult:
    best_x: np.ndarray
    best_cost: float
    best_index: int
    convergence: np.ndarray
    best_history: np.ndarray
    iterations_run: int


def levy_sigma(beta: float = 1.5) -> float:
    """Scale parameter for Mantegna's Levy flight approximation (0 < beta < 2)."""
    if not (0.0 < beta < 2.0):
        raise ValueError(f"levy_beta must lie strictly in (0, 2); got {beta}.")
    num = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    den = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    return (num / den) ** (1.0 / beta)


def levy_step(dim: int, sigma: float, rng: np.random.Generator, beta: float = 1.5) -> np.ndarray:
    """Draw a heavy-tailed Levy flight step vector."""
    u = rng.normal(0.0, sigma, size=dim)
    v = rng.normal(0.0, 1.0, size=dim)
    return u / (np.abs(v) ** (1.0 / beta))


def _validate_config(cfg: FPAConfig) -> None:
    if cfg.pop_size < 2:
        raise ValueError(
            f"pop_size must be >= 2 for distinct-peer local pollination; got {cfg.pop_size}."
        )
    if cfg.max_iter < 1:
        raise ValueError(f"max_iter must be >= 1; got {cfg.max_iter}.")
    if not (0.0 <= cfg.switch_prob <= 1.0):
        raise ValueError(f"switch_prob must lie in [0, 1]; got {cfg.switch_prob}.")
    if cfg.decay_scale < 0.0 or cfg.decay_rate < 0.0:
        raise ValueError("decay_scale and decay_rate must be non-negative.")
    if not (0.0 < cfg.levy_beta < 2.0):
        raise ValueError(f"levy_beta must lie strictly in (0, 2); got {cfg.levy_beta}.")
    if cfg.tol < 0.0:
        raise ValueError(f"tol must be non-negative; got {cfg.tol}.")
    if cfg.patience is not None and cfg.patience < 1:
        raise ValueError(f"patience must be >= 1 when set; got {cfg.patience}.")


def _validate_bounds(lower_bounds: np.ndarray, upper_bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lb = np.asarray(lower_bounds, dtype=float)
    ub = np.asarray(upper_bounds, dtype=float)
    if lb.ndim != 1 or ub.ndim != 1 or lb.shape != ub.shape or lb.size == 0:
        raise ValueError("lower_bounds and upper_bounds must be non-empty 1D arrays of equal length.")
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError("lower_bounds and upper_bounds must contain only finite values.")
    if np.any(lb > ub):
        raise ValueError("Every entry of lower_bounds must be <= upper_bounds.")
    return lb, ub


def _validate_initial_population(
    pop: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    pop_size: int,
    is_feasible: Optional[Callable[[np.ndarray], bool]],
) -> np.ndarray:
    """Enforce shape, finiteness, box-bound, and feasibility invariants on starting states."""
    arr = np.asarray(pop, dtype=float)
    expected_shape = (pop_size, lb.shape[0])
    if arr.shape != expected_shape:
        raise ValueError(
            f"init_population returned shape {arr.shape}; expected {expected_shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("init_population contains non-finite values (NaN or inf).")
    if np.any(arr < lb) or np.any(arr > ub):
        raise ValueError("init_population contains points outside [lower_bounds, upper_bounds].")

    if is_feasible is not None:
        for idx, ind in enumerate(arr):
            if not is_feasible(ind):
                raise ValueError(
                    f"Initial agent {idx} at {ind.tolist()} violates problem.is_feasible."
                )

    return arr.copy()


def _default_init_population(
    problem: OptimizationProblem,
    lb: np.ndarray,
    ub: np.ndarray,
    pop_size: int,
    rng: np.random.Generator,
    max_attempts_per_agent: int = 500,
) -> np.ndarray:
    """Sample feasible starting points inside box bounds (applying repair if set)."""
    dim = lb.shape[0]
    pop = np.empty((pop_size, dim), dtype=float)

    filled = 0
    for _ in range(pop_size * max_attempts_per_agent):
        candidate = rng.uniform(lb, ub)
        if problem.repair is not None:
            candidate = np.clip(problem.repair(candidate), lb, ub)
        if problem.is_feasible is None or problem.is_feasible(candidate):
            pop[filled] = candidate
            filled += 1
            if filled == pop_size:
                return pop

    raise RuntimeError(
        f"Could only sample {filled}/{pop_size} feasible starting points. "
        "Provide a custom `init_population` or relax constraints."
    )


def solve_fpa(problem: OptimizationProblem, cfg: FPAConfig) -> FPAResult:
    """Run constrained FPA on any problem implementing OptimizationProblem."""
    _validate_config(cfg)
    lb, ub = _validate_bounds(problem.lower_bounds, problem.upper_bounds)

    rng = np.random.default_rng(cfg.seed)
    dim = lb.shape[0]
    sigma = levy_sigma(cfg.levy_beta)

    if problem.init_population is not None:
        raw_pop = problem.init_population(rng, cfg.pop_size)
        pop = _validate_initial_population(raw_pop, lb, ub, cfg.pop_size, problem.is_feasible)
    else:
        pop = _default_init_population(problem, lb, ub, cfg.pop_size, rng)

    costs = np.array([float(problem.objective(ind)) for ind in pop], dtype=float)
    if not np.all(np.isfinite(costs)):
        raise ValueError("Objective function returned non-finite cost on initial population.")

    if problem.on_accept is not None:
        for idx in range(cfg.pop_size):
            problem.on_accept(idx, pop[idx].copy(), float(costs[idx]))

    best_idx = int(np.argmin(costs))
    best_x = pop[best_idx].copy()
    best_cost = float(costs[best_idx])

    convergence = np.empty(cfg.max_iter, dtype=float)
    best_history = np.empty((cfg.max_iter, dim), dtype=float)

    stale_iters = 0
    iterations_run = 0

    for it in range(cfg.max_iter):
        iterations_run = it + 1
        eps = cfg.decay_scale * math.exp(-cfg.decay_rate * iterations_run / cfg.max_iter)
        prev_best = best_cost

        for i in range(cfg.pop_size):
            if rng.random() < cfg.switch_prob:
                step = levy_step(dim, sigma, rng, cfg.levy_beta)
                candidate = pop[i] + step * (pop[i] - best_x)
            else:
                r1 = int(rng.integers(0, cfg.pop_size - 1))
                if r1 >= i:
                    r1 += 1
                candidate = pop[i] + eps * (best_x - pop[r1])

            candidate = np.clip(candidate, lb, ub)
            if problem.repair is not None:
                candidate = np.clip(problem.repair(candidate), lb, ub)

            if problem.accept_step is not None and not problem.accept_step(pop[i], candidate):
                continue

            if problem.is_feasible is not None and not problem.is_feasible(candidate):
                continue

            cand_cost = float(problem.objective(candidate))
            if not math.isfinite(cand_cost):
                continue

            if cand_cost < costs[i]:
                pop[i] = candidate
                costs[i] = cand_cost

                if problem.on_accept is not None:
                    problem.on_accept(i, candidate.copy(), cand_cost)

                if cand_cost < best_cost:
                    best_idx = i
                    best_x = candidate.copy()
                    best_cost = cand_cost

        convergence[it] = best_cost
        best_history[it] = best_x

        if cfg.target_cost is not None and best_cost <= cfg.target_cost:
            break

        if cfg.patience is not None:
            if abs(prev_best - best_cost) <= cfg.tol:
                stale_iters += 1
                if stale_iters >= cfg.patience:
                    break
            else:
                stale_iters = 0

    return FPAResult(
        best_x=best_x,
        best_cost=best_cost,
        best_index=best_idx,
        convergence=convergence[:iterations_run],
        best_history=best_history[:iterations_run],
        iterations_run=iterations_run,
    )
