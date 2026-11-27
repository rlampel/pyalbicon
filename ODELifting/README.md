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

By default, convergence plots are shown for each problem. The following flags at the top of `benchmark.py` control optional output:

| Flag | Default | Description |
|---|---|---|
| `log_results` | `False` | Write iteration counts to `results/benchmark.log` |
| `plot_contr_region` | `False` | Plot local contraction as a heatmap (Table 3 in paper) |
| `plot_iter_region` | `False` | Plot required iterations as a heatmap |
| `plot_auto_lift` | `False` | Animate the lifting selection at each Newton step |
| `plot_results` | `True` | Plot convergence comparison |
| `verbose` | `False` | Print all Newton iterations to stdout |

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

The distance benchmark on this problem compares single shooting, graph lifting and
heuristic + auto from start points $x_{\text{ref}}(0) + r\,u_j$ in three sweeps (over $n_y$, over
$\lambda_{\max} T$ and over $F$):

```bash
python lorenz96_benchmark.py                                     # all sweeps (parallel, resumable)
python lorenz96_benchmark.py --sweeps dim --dims 10 20 --dirs 2  # small run
python lorenz96_benchmark.py --summary                           # rewrite summary.txt only
```

Results are written to `results/lorenz96_benchmark/` (`runs.csv`, `configs.csv` with
$\lambda_{\max}$ and condition numbers, `summary.txt` with success rates and iterations).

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
│   ├── lifting.py          # Graph lifting and automatic lifting
│   ├── newton.py           # Newton's method with trust-region damping
│   ├── create_bvp.py       # BVP assembly utilities
│   ├── initialization.py   # Initialization strategies
│   ├── condensing.py       # Condensing for multiple shooting
│   ├── get_problem.py      # Problem loader
│   ├── heatmap.py          # Contraction region heatmaps
│   ├── heatmap_iter.py     # Iteration count heatmaps
│   ├── newton_path.py      # Newton path visualization
│   └── plot_states.py      # State trajectory plots
├── benchmark.py            # Main benchmark (T19–T33)
├── lotka_path.py           # Lotka-Volterra Newton path demo
├── random_ode_benchmark.py # Large-scale scalability benchmark
├── lorenz96_benchmark.py   # Distance benchmark on the Lorenz-96 BVP
└── results/                # Output logs and figures
```

## References

[1] Mazzia, F., Cash, J.R.: *A Fortran Test Set for Boundary Value Problem Solvers*, vol. 1648 (2015)

[2] Lampel, R., Sager, S.: *On liftings that improve convergence properties of Newton's Method for Boundary Value Optimization Problems*
