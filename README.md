# Constrained Flower Pollination Algorithm (FPA) for Engineering Design

Standalone Python refactoring and engineering extension of a graduate Optimal Mechanical Design course project (Amirkabir University of Technology), implementing a reusable constrained Flower Pollination Algorithm (FPA) solver applied to two benchmark problems:

1. **2D Mobile Robot Path Planning** (`path_planning.py`)
2. **Cylindrical Pressure Vessel Cost Minimization** (`pressure_vessel.py`)

## Attribution & Individual Contribution

* **Published baselines (not original):**
  * Core Flower Pollination Algorithm structure (Yang, 2012) and Mantegna's symmetric $\alpha$-stable Lévy flight generator.
  * 4-variable cylindrical pressure-vessel equations (Sandgren, 1990; Kannan & Kramer, 1994).
* **Original course context:** Co-authored MATLAB prototype and report (Farid Rashidi & Alireza Ebrahimi, *Optimal Design of Mechanical Components*, Amirkabir University of Technology, July 2022).
* **Sole authorship of the Python implementation & extensions (Farid Rashidi):**
  * Decoupled, problem-agnostic `fpa_solver.py` engine with strict hyperparameter, box-bound, and custom-initializer validation.
  * **Path planning:** Replaced point-only feasibility checks and blind block-averaging with exact swept line-segment-to-circle clearance verification, per-agent connected trail tracking (preventing cross-branch jumping), and collision-guarded Laplacian path smoothing.
  * **Pressure vessel:** Replaced scalar `[0, 200]` bounds and infeasible random starts with per-variable box bounds, feasible initialization, and a mixed-integer repair hook enforcing standard ASME $\tfrac{1}{16}\text{-in}$ rolled-steel plate gauges alongside a continuous-relaxation comparison.
  * Automated `pytest` suite (`tests/test_fpa.py`) verifying solver edge cases, corner-cutting prevention, smoothing safety, and ASME feasibility.

## Benchmark Note: Pressure Vessel Length Limit

In `pressure_vessel.py`, inequality constraint $g_4(x) = L - 240 \le 0$ is kept alongside the default box upper bound `max_length = 200.0`. This mirrors the original Sandgren / Kannan–Kramer benchmark convention (where $10 \le L \le 200$ makes $g_4$ redundant). Passing `max_length=240.0` reproduces the relaxed variant used in later metaheuristic benchmarks. The discrete ASME optimum lies at $L^* \approx 176.64\text{ in}$ (strictly interior to both limits), while the continuous relaxation saturates at whichever upper bound is active (cost $\approx 5885.3$ at $L = 200$).

## Setup & Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run either engineering problem directly:

```bash
python path_planning.py
python pressure_vessel.py
```

Run the automated test suite:

```bash
python -m pytest -v
```
