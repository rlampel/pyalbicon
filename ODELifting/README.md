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

## Project Structure

```
ODELifting/
├── apps/                   # BVP problem definitions
│   ├── base_class.py       # Abstract BVP base class
│   ├── bvp_19.py – bvp_33.py  # Benchmark problems T19–T33
│   ├── bvp_42.py           # Random large-scale BVP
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
└── results/                # Output logs and figures
```

## References

[1] Mazzia, F., Cash, J.R.: *A Fortran Test Set for Boundary Value Problem Solvers*, vol. 1648 (2015)

[2] Lampel, R., Sager, S.: *On liftings that improve convergence properties of Newton's Method for Boundary Value Optimization Problems*
