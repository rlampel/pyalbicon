# ODE BVP Lifting

Code accompanying the paper:

> **Lampel, R., Sager, S.**: *On liftings that improve convergence properties of Newton's Method for Boundary Value Optimization Problems*

This repository implements and benchmarks several lifting strategies for Newton's method applied to boundary value problems (BVPs) arising from optimal control.

## Overview

Newton's method for BVPs can suffer from poor convergence depending on the choice of intermediate variables (the "lifting"). This code provides:

- **No lifting** — standard Newton on the original problem
- **Graph lifting** — selects the lifting with the best residual contraction once at the start (Algorithm 4 in the paper)
- **Automatic lifting** — reselects the optimal lifting at every Newton iteration (Section 3.4.3 in the paper)
- **Heuristic + auto** — combines heuristic initial values with automatic lifting
- **Full multiple shooting** — lifted at every grid node (baseline)

On top of exact Newton, the code also contains **quasi-Newton (Broyden) variants** of these
strategies, including a block-wise Broyden update that preserves the sparsity of the lifted
Jacobian. Distance-based benchmarks measure how success rate and cost of each method depend
on the distance of the start point from a reference solution.

## Requirements

- Python 3.8+
- [CasADi](https://web.casadi.org/) (`casadi`)
- NumPy (`numpy`)
- SciPy (`scipy`)
- Matplotlib (`matplotlib`)
- tqdm (`tqdm`)

Install dependencies with:

```bash
pip install casadi numpy scipy matplotlib tqdm
```

## Usage

### Standard benchmark (problems T19–T33)

Solves benchmark problems T19–T33 from [[1]](#references) and compares convergence across lifting strategies:

```bash
python benchmark.py
```

Each problem is solved with no lifting, full multiple shooting, graph lifting, automatic lifting and heuristic + auto. The following flags at the top of `benchmark.py` control the output:

| Flag | Default | Description |
|---|---|---|
| `log_results` | `False` | Write iteration counts to `results/benchmark.log` |
| `plot_contr_region` | `True` | Plot local contraction as heatmaps (Table 3 in paper) |
| `plot_iter_region` | `True` | Plot required iterations as heatmaps |
| `plot_auto_lift` | `False` | Animate the lifting selection at each Newton step |
| `plot_results` | `False` | Plot convergence comparison |
| `plot_delay` | `0.5` | Seconds each Newton iteration of the automatic lifting is shown |
| `result_delay` | `3` | Seconds each convergence plot is shown |
| `verbose` | `False` | Print all Newton iterations to stdout |

The heatmaps compare single shooting, graph lifting, heuristic + auto and full multiple shooting side by side.

### Lotka-Volterra Newton path

Plots the Newton path for the Lotka-Volterra BVP (Example 2 in the paper):

```bash
python lotka_path.py
```

The damping parameter $\lambda$ and the custom initialization can be adjusted at the top of `lotka_path.py`.

### Large-scale random ODE benchmark

Runs the scalability benchmark from Section 4.5 of the paper over random large-scale ODE BVPs:

```bash
python random_ode_benchmark.py
```

Results are saved to `results/random_ode_benchmark.log`. The problem dimensions and number of repetitions per dimension can be configured at the top of `random_ode_benchmark.py`.

### Distance benchmarks (problems T19–T33)

Both scripts compute a reference solution $x^*$ for each problem and start every method from
$x_0 = x^* + r\,u_j$ with fixed random unit directions $u_j$ (the same for every radius and
method). For each run they record convergence (and to which root), iterations, and the cost in
ODE segment integrations and exact Jacobian evaluations.

`distance_benchmark.py` compares **quasi-Newton** methods: unlifted Broyden, a lifting chosen
once with dense or block-wise Broyden, full multiple shooting with dense or block-wise Broyden,
and Algorithm 4 (lifting re-chosen in every iteration), each with forward-simulation (FSInit)
or custom initialization where applicable.

`newton_distance_benchmark.py` uses the same protocol with **exact Newton** steps: single
shooting, full multiple shooting, DP-based lifting in every iteration (`dp`), a lifting that
only grows (`dp_grow`), and a lifting fixed after the first iteration (`dp_fixed`), again
with FSInit or custom initialization.

```bash
python distance_benchmark.py --check                      # consistency checks against utils/
python distance_benchmark.py --problems 19 20 --dirs 4    # small run
python distance_benchmark.py                              # full run (T19-T33)
python distance_benchmark.py --plot                       # figures + summary table
```

`newton_distance_benchmark.py` accepts the same commands. Further options (radii, number of
directions, number of shooting intervals, integrator `rk`/`cvodes`, tolerances, workers) are
listed by `--help`. Runs are appended to a CSV file in `results/distance/` or
`results/newton_distance_noendlift/` (changed with `--outdir`). Completed runs are skipped,
so you can restart an interrupted run.

### Quasi-Newton experiments

These scripts are configured by variables at the top of each file and show their results as
convergence plots:

- `qn_benchmark.py` compares unlifted Broyden, graph lifting with dense and block-wise
  Broyden updates, and automatic lifting with block-wise Broyden on the benchmark problems.
  With `log_results = True` it writes the iteration counts as LaTeX table rows to
  `results.log` (a stored example is included).
- `kappa_benchmark.py` compares dense and block-wise Broyden on the fully lifted problems
  T19–T24 for 4 and 32 shooting intervals.
- `param_bvp.py` compares dense and block-wise Broyden (`blockwise_broyden_param`) on random
  linear BVPs with a parameter and an interior-point (midpoint) condition, built with
  `create_bvp.create_midpoint_bvp`.

### Lorenz-96 two-point BVP

`apps/lorenz96.py` is a scalable, nonlinear (chaotic for large forcing) test problem

$$\dot y_i = (y_{i+1}-y_{i-2})\,y_{i-1} - y_i + F,\qquad i=1,\dots,n_y \text{ (cyclic)},$$

with the complementary half-conditions
$R(y(0),y(T)) = \big(P_{\text{odd}}(y(0)-x_{\text{ref}}(0)),\ P_{\text{even}}(y(T)-x_{\text{ref}}(T))\big)$.
The reference trajectory $x_{\text{ref}}$ starts on the attractor (after a discarded spin-up) and
is computed with the same discrete flow as `utils/create_bvp.py`, so it is an exact root of the
discretised residual for every lifting on the problem grid. It is loaded with keyword arguments:

```python
import utils.get_problem as get_problem
problem = get_problem.get_problem("lorenz96", x_dim=40, F=8.0, lyap_times=2.0,
                                  num_lifts=10, seed=0, init_radius=0.5)
problem.T                          # horizon T = lyap_times / lambda_max (or pass T=... directly)
problem.lyapunov_exponent()        # estimated lambda_max (~1.66 for n_y = 40, F = 8)
problem.get_reference_solution()   # x_ref at the grid nodes, shape (num_lifts + 1, x_dim)
problem.jacobian_condition()       # cond of the Jacobian of G at x_ref (unlifted by default)
```

`get_init()` returns $x_{\text{ref}}(0) + r\,u$ with $r$ = `init_radius` and a random unit
vector $u$ (seed `init_seed`). For non-chaotic forcing ($\lambda_{\max} \le 0$, e.g. $F < 1$) the
horizon has to be given directly via `T`.

Passing `kappa` selects a forward-backward variant $\dot y = a(t)\,g(y)$ with
$a(t) = \kappa \sin(2\pi m t/T) + \varepsilon$, where $g$ is the Lorenz-96 right-hand side.
Its pieces are strongly nonlinear, but the map over the whole horizon is nearly the identity.
See the docstring of `apps/lorenz96.py` for details.

`lorenz96_benchmark.py` runs a distance benchmark on this problem. It starts every method from
$x_{\text{ref}}(0) + r\,u_j$ and compares single shooting, graph lifting, heuristic + auto,
FSInit + auto, full multiple shooting, and two multiple shooting variants: `ms_switch` switches
to single shooting, and `shrink` reduces the lifting during the iteration. There are four sweeps:
over $n_y$ (`dim`), over $\lambda_{\max} T$ (`lyap`), over $F$ (`forcing`), and over the
parameters of the forward-backward variant (`reverse`):

```bash
python lorenz96_benchmark.py                                     # all sweeps (parallel, resumable)
python lorenz96_benchmark.py --sweeps dim --dims 10 20 --dirs 2  # small run
python lorenz96_benchmark.py --sweeps reverse --n 20 --kappas 2 4 --epsilons 0 0.05
python lorenz96_benchmark.py --summary                           # rewrite summary.txt only
python lorenz96_benchmark.py --integrator cvodes                 # adaptive integrator instead of RK4
```

Results are written to `results/lorenz96_benchmark/` (with the suffix `_cvodes` for
`--integrator cvodes`): `runs.csv`, `configs.csv` with $\lambda_{\max}$ and condition
numbers, `config.json` with the run settings, and `summary.txt` with success rates and
iterations. By default the Newton systems are solved by condensing and the Jacobians are
assembled per segment (`--linear-solve`, `--jacobian`).

## Project Structure

```
ODELifting/
├── apps/                   # BVP problem definitions
│   ├── base_class.py       # Abstract BVP base class
│   ├── bvp_19.py – bvp_33.py  # Benchmark problems T19–T33
│   ├── bvp_42.py           # Random large-scale BVP
│   ├── lorenz96.py         # Scalable nonlinear Lorenz-96 BVP with known solution
│   └── lotka_volterra.py   # Lotka-Volterra BVP
├── utils/                  # Core algorithms
│   ├── lifting.py          # Graph lifting (shortest path over lifting candidates)
│   ├── newton.py           # Newton's method, trust-region damping, automatic lifting,
│   │                       #   dense and condensed linear solves
│   ├── quasi_newton.py     # Quasi-Newton method and automatic lifting with Broyden updates
│   ├── qn_updates.py       # Jacobian initializations and (block-wise) Broyden/BFGS/SR1/DFP updates
│   ├── create_bvp.py       # BVP assembly (lifted residual, segment-wise Jacobian,
│   │                       #   midpoint and condensing variants)
│   ├── initialization.py   # Initialization strategies
│   ├── condensing.py       # Condensed Newton for multiple shooting
│   ├── get_problem.py      # Problem loader
│   ├── heatmap.py          # Contraction region heatmaps
│   ├── heatmap_iter.py     # Iteration count heatmaps
│   ├── newton_path.py      # Newton path visualization
│   └── plot_states.py      # State trajectory plots
├── benchmark.py                 # Main benchmark (T19–T33)
├── distance_benchmark.py        # Distance benchmark, quasi-Newton methods (T19–T33)
├── newton_distance_benchmark.py # Distance benchmark, exact Newton methods (T19–T33)
├── qn_benchmark.py              # Quasi-Newton comparison of lifting strategies
├── kappa_benchmark.py           # Dense vs. block-wise Broyden for different grid sizes
├── param_bvp.py                 # Broyden variants on random parametric midpoint BVPs
├── lotka_path.py                # Lotka-Volterra Newton path demo
├── random_ode_benchmark.py      # Large-scale scalability benchmark
├── lorenz96_benchmark.py        # Distance benchmark on the Lorenz-96 BVP
└── results.log                  # Example output of qn_benchmark.py
```

Scripts write their logs and CSV files to `results/`, which is created automatically when needed.

## References

[1] Mazzia, F., Cash, J.R.: *A Fortran Test Set for Boundary Value Problem Solvers*, vol. 1648 (2015)

[2] Lampel, R., Sager, S.: *On liftings that improve convergence properties of Newton's Method for Boundary Value Optimization Problems*
