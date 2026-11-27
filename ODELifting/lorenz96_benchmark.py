"""Distance-based benchmark on the Lorenz-96 two-point BVP (apps/lorenz96.py).

For every problem configuration (n_y, F, horizon) the BVP has the known solution x_ref. All
methods start from

    s0 = x_ref(0) + r * u_j,     u_j random unit vectors (same for every radius and method),

and a run counts as a success if it converges to x_ref (relative distance of the initial node
to x_ref(0) below --root-tol). Converging to another root of the BVP is recorded separately.

Methods (as in benchmark.py / random_ode_benchmark.py):
    single      single shooting: Newton on the unlifted problem from s0
    graph       graph lifting: FSInit from s0, one Newton step on the full lifting, lifting
                chosen once by best_graph_lift on the step values, then Newton on that lifting
    heur_auto   heuristic + auto: constant candidates s0 at every node, lifting chosen by
                best_graph_lift, then auto_lifted_newton (lifting re-chosen in every iteration)
    dp_fsinit   FSInit + auto: FSInit from s0, then auto_lifted_newton (lifting re-chosen in
                every iteration), i.e. heur_auto without the heuristic initialization
    multiple    multiple shooting: lifted at every grid node except the end point, FSInit from
                s0, Newton on the full lifting
    ms_switch   multiple shooting (FSInit from s0) with two checks after every Newton step:
                1) if FSInit from the new initial node s(0) has a smaller residual than the
                   Newton iterate, the iterate is replaced by it;
                2) if 1) replaced it, the single shooting contraction
                   ||F_ss(s_k(0))|| / ||F_ss(s_{k-1}(0))|| is checked (both residuals are
                   known from the FSInit integrations, no extra Newton step); if it is below
                   1, Newton continues on the single shooting problem for all remaining
                   iterations; runs.csv records in switch_iter the number of multiple
                   shooting steps before the switch (empty if it never switched)
    shrink      multiple shooting (FSInit from s0) whose lifting L shrinks: every iteration
                takes a Newton step on L, selects I_sel within L by best_graph_lift (only
                the nodes of L as candidates) and replaces the iterate by its reduction to
                I_sel (FSInit at all other nodes), as heur_auto does. Before selecting, the
                new iterate is also reduced to the previous I_sel: if its residual is below
                that of the previous (reduced) iterate, i.e. the lifting I_sel contracts on
                its own, L := I_sel for all remaining iterations (down to single shooting).
                runs.csv records every shrink in shrinks as "iteration:number of nodes"

Sweeps (each one varies a single knob):
    dim         n_y in --dims, F = --F, horizon lambda_max * T = --lyap-time
    lyap        n_y = --n, F = --F, lambda_max * T in --lyap-times
    forcing     n_y = --n, F in --forcings, fixed horizon T = --T (small F is not chaotic, so
                the horizon cannot be given in Lyapunov times there)
    reverse     forward-backward variant y' = a(t) g(y), a(t) = kappa sin(2 pi m t / T) + eps
                (see apps/lorenz96.py): n_y in --reverse-dims (default --n), F = --F, horizon
                T = --T, every combination of kappa in --kappas, eps in --epsilons and
                m in --periods. The pieces are pushed forward and
                pulled back along the chaotic flow of g, the map over the whole horizon is
                that flow over pseudo-time eps * T (identity for eps = 0), so single shooting
                sees a nearly linear problem and full lifting the nonlinear pieces.
                configs.csv records lyap_stretch = lambda_max * max_t |A(t)| (= lyap_time for
                the autonomous sweeps)

Output (in --out, default results/lorenz96_benchmark/):
    runs.csv       one row per (configuration, radius, direction, method); runs that are
                   already in the file are skipped, so an interrupted run can be restarted.
                   A configuration in several sweeps (e.g. n_y = 40, lambda_max * T = 2 in
                   dim and lyap) is run once and stored under the first sweep
    configs.csv    per (sweep, configuration): T, lambda_max, lambda_max * T and the condition
                   number of the Jacobian of G at x_ref (unlifted and fully lifted); this
                   defines which configurations summary.txt lists under each sweep
    config.json    settings of the run
    summary.txt    success rates and mean iterations per configuration, radius and method

Usage:
    python lorenz96_benchmark.py --sweeps dim --dims 10 20 --dirs 2    # small run
    python lorenz96_benchmark.py                                        # all sweeps
    python lorenz96_benchmark.py --sweeps reverse --n 20 --kappas 2 4 --epsilons 0 0.05
    python lorenz96_benchmark.py --summary                              # only summary.txt
    python lorenz96_benchmark.py --integrator cvodes    # cvodes instead of RK4, results in
                                                        # results/lorenz96_benchmark_cvodes/
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

METHODS = ["single", "graph", "heur_auto", "multiple", "ms_switch", "shrink", "dp_fsinit"]
LABELS = {"single": "single shooting", "graph": "graph lifting",
          "heur_auto": "heuristic + auto", "multiple": "multiple shooting",
          "ms_switch": "MS + FSInit/SS switch", "shrink": "MS + shrinking lifting",
          "dp_fsinit": "FSInit + auto"}
CSV_FIELDS = ["sweep", "config", "x_dim", "F", "T", "lyap_time", "kappa", "eps", "periods",
              "radius",
              "direction",
              "method", "status", "root", "iters", "final_res", "dist_to_ref", "wall_time",
              "switch_iter", "shrinks"]
CONFIG_FIELDS = ["sweep", "config", "x_dim", "F", "T", "lambda_max", "lyap_time",
                 "cond_single", "cond_full", "kappa", "eps", "periods", "lyap_stretch"]


# --- problem configurations ----------------------------------------------------------------
def configurations(args):
    """List of (sweep, name, constructor kwargs)."""
    out = []
    if "dim" in args.sweeps:
        for n in args.dims:
            out.append(("dim", "n%d_F%g_lt%g" % (n, args.F, args.lyap_time),
                        {"x_dim": n, "F": args.F, "lyap_times": args.lyap_time}))
    if "lyap" in args.sweeps:
        for lt in args.lyap_times:
            out.append(("lyap", "n%d_F%g_lt%g" % (args.n, args.F, lt),
                        {"x_dim": args.n, "F": args.F, "lyap_times": lt}))
    if "forcing" in args.sweeps:
        for F in args.forcings:
            out.append(("forcing", "n%d_F%g_T%g" % (args.n, F, args.T),
                        {"x_dim": args.n, "F": F, "T": args.T}))
    if "reverse" in args.sweeps:
        for n in (args.reverse_dims or [args.n]):
            for eps in args.epsilons:
                for kappa in args.kappas:
                    for m in args.periods:
                        out.append(("reverse", "n%d_F%g_T%g_k%g_e%g%s" % (
                            n, args.F, args.T, kappa, eps, "" if m == 1 else "_m%d" % m),
                            {"x_dim": n, "F": args.F, "T": args.T, "kappa": kappa,
                             "eps": eps, "periods": m}))
    for _, _, kw in out:
        kw.update(num_lifts=args.num_lifts, seed=args.seed)
    return out


def use_integrator(plugin, int_tol):
    """Replace CasADi's fixed-step 'rk' integrator by `plugin` (e.g. 'cvodes', adaptive BDF
    with abstol = reltol = int_tol) everywhere in this process: in the reference trajectory
    of apps/lorenz96.py, in utils/create_bvp.py and in the FSInit / graph-lifting code of
    utils/initialization.py, which all create 'rk' integrators. utils/ itself is unchanged.
    A failed numeric integration (cvodes raises, e.g. on blow-up) returns NaN, which is what
    'rk' produces in that case; inside an assembled residual G the failure propagates as a
    RuntimeError and the run is recorded with status 'error'."""
    if plugin == "rk":
        return
    import casadi as cs
    if getattr(cs.integrator, "_replaced_by", None) == plugin:
        return
    original = cs.integrator
    opts = {"show_eval_warnings": False, "error_on_fail": True, "verbose": False,
            "abstol": int_tol, "reltol": int_tol}

    class SafeIntegrator:
        def __init__(self, f):
            self.f = f

        def __call__(self, *a, **kw):
            try:
                return self.f(*a, **kw)
            except RuntimeError:
                return {"xf": cs.DM.nan(self.f.size1_out("xf"))}

        def __getattr__(self, name):
            return getattr(self.f, name)

    def integrator(name, p, ode, *args):
        if p != "rk":
            return original(name, p, ode, *args)
        args = list(args)
        if args and isinstance(args[-1], dict):
            args[-1] = opts
        else:
            args.append(opts)
        return SafeIntegrator(original(name, plugin, ode, *args))

    integrator._replaced_by = plugin
    cs.integrator = integrator


def make_problem(kwargs, radius=0.0, direction=0):
    from apps.lorenz96 import Problem
    return Problem(init_radius=radius, init_seed=direction, **kwargs)


# --- methods -------------------------------------------------------------------------------
def run_method(problem, method, tol, max_iter, info=None, condensing=True,
               segment_jacobian=True):
    """Run one method from problem.get_init(); returns (iterations, final residual, final
    value of the initial node s(0)). With condensing=True every Newton system is solved by
    condensing (utils.newton.solve_condensed), else by a dense LU. With segment_jacobian=True
    the Jacobians are assembled from the stretch sensitivities (utils.create_bvp.
    segment_jacobian), else by differentiating the residual as a whole. ms_switch stores in the dict `info` (if given) the
    number of multiple shooting steps before it switched to single shooting under
    "switch_iter" (not set if it never switched)."""
    import casadi as cs
    import utils.create_bvp as create_bvp
    import utils.initialization as initialization
    import utils.lifting as lifting
    import utils.newton as newton

    ode, R = problem.get_ode(), problem.get_boundary_fct()
    init = problem.get_init()
    d = init["s_dim"]
    tp = problem.time_points()
    N = len(tp) - 1
    opts = {"TOL": tol, "max_iter": max_iter, "verbose": False,
            "condense_dim": d if condensing else None, "condensing": condensing,
            "segment_jacobian": segment_jacobian}

    def jacobian(B):
        if segment_jacobian:
            return create_bvp.jacobian_function(B)
        S = cs.MX.sym("S", B.size1_in(0))
        return cs.Function("DB", [S], [cs.jacobian(B(S), S)])

    def solve(J, g):
        return newton.linear_solve(J, g, d if condensing else None)

    if method == "single":
        B = create_bvp.create_bvp(ode, R, {"time": tp, "lift": [1] + [0] * N}, d)
        x, f = newton.newton(B, init["s_start"], opts)
        return len(f) - 1, float(f[-1]), np.array(x[:d]).ravel()

    # full lifting: every node except the end point t_N, where a lifting variable would only
    # add the trivial equation x(t_N) - s_N = 0
    full_lift = [1] * N + [0]

    if method == "multiple":
        s_init = initialization.initialize(init, {"time": tp}, ode)[:d * N]  # FSInit
        B = create_bvp.create_bvp(ode, R, {"time": tp, "lift": full_lift}, d)
        x, f = newton.newton(B, s_init, opts)
        return len(f) - 1, float(f[-1]), np.array(x[:d]).ravel()

    if method == "ms_switch":
        def fsinit(s0):  # all shooting nodes from the initial node s0
            return initialization.initialize({"s_start": s0, "s_dim": d}, {"time": tp},
                                             ode)[:d * N]

        B_ms = create_bvp.create_bvp(ode, R, {"time": tp, "lift": full_lift}, d)
        DB_ms = jacobian(B_ms)
        s = fsinit(init["s_start"])
        res = float(cs.norm_2(B_ms(s)))
        f = [res]
        res_ss_prev = res  # FSInit state: the residual is the single shooting residual
        switched = False
        while res > tol and len(f) - 1 < max_iter:
            s = s - solve(DB_ms(s), B_ms(s))  # multiple shooting step
            res = float(cs.norm_2(B_ms(s)))
            if not np.isfinite(res):
                f.append(res)
                break
            s_fs = fsinit(s[:d])
            res_ss = float(cs.norm_2(B_ms(s_fs)))  # = single shooting residual at s(0)
            if res_ss < res:  # 1) FSInit reduces the residual
                s, res = s_fs, res_ss
                if res_ss < res_ss_prev:  # 2) single shooting contraction below 1
                    switched = True
            res_ss_prev = res_ss
            f.append(res)
            if switched:
                if info is not None:
                    info["switch_iter"] = len(f) - 1
                break
        if switched and res > tol and len(f) - 1 < max_iter:
            B_ss = create_bvp.create_bvp(ode, R, {"time": tp, "lift": [1] + [0] * N}, d)
            x, f_ss = newton.newton(B_ss, s[:d], dict(opts, max_iter=max_iter - (len(f) - 1)))
            f += [float(v) for v in f_ss[1:]]
            s = x
        return len(f) - 1, float(f[-1]), np.array(s[:d]).ravel()

    if method == "shrink":
        def complete(x, lift):  # all N + 1 nodes from the values x at the lifted nodes
            return initialization.initialize({"s_start": x[:d], "sol": x, "s_dim": d},
                                             {"time": tp, "lift": lift}, ode)

        def system(lift):  # Newton system of a lifting and its Jacobian
            B = create_bvp.create_bvp(ode, R, {"time": tp, "lift": lift}, d)
            return B, jacobian(B)

        B_full, _ = system(full_lift)
        resid = lambda all_nodes: float(cs.norm_2(B_full(all_nodes[:d * N])))
        L = list(full_lift)
        B_L, DB_L = system(L)
        all_nodes = complete(init["s_start"], [0] * (N + 1))  # FSInit
        res = resid(all_nodes)
        f, I_prev, shrinks = [res], None, []
        while res > tol and len(f) - 1 < max_iter:
            x = initialization.select_states(all_nodes, d, L)
            x = x - solve(DB_L(x), B_L(x))  # Newton step on the lifting L
            new_nodes = complete(x, L)
            if not np.all(np.isfinite(np.array(new_nodes))):
                f.append(float("nan"))
                all_nodes = new_nodes
                break
            # does the previous selection I_prev contract on its own?
            if I_prev is not None and I_prev != L:
                red = complete(initialization.select_states(new_nodes, d, I_prev), I_prev)
                if resid(red) < res:  # res = residual of the previous iterate reduced to I_prev
                    L = I_prev
                    B_L, DB_L = system(L)
                    shrinks.append("%d:%d" % (len(f), sum(L[:N])))
            # select I_sel within L and eliminate all other nodes via FSInit
            cand = [i for i in range(N) if L[i] or i == 0]
            pts = lifting.best_graph_lift(ode, R, [tp[i] for i in cand],
                                          initialization.select_states(new_nodes, d, L), tp,
                                          d, parallel=False)
            I_prev = initialization.convert_lifting(pts, tp)
            I_prev[0], I_prev[N] = 1, 0
            all_nodes = complete(initialization.select_states(new_nodes, d, I_prev), I_prev)
            res = resid(all_nodes)
            f.append(res)
        if info is not None:
            info["shrinks"] = ";".join(shrinks)
        return len(f) - 1, float(f[-1]), np.array(all_nodes[:d]).ravel()

    if method == "graph":
        grid = {"time": tp, "lift": [0] * (N + 1)}
        s_init = initialization.initialize(init, grid, ode)[:d * N]  # FSInit
        grid["lift"] = full_lift
        B_all = create_bvp.create_bvp(ode, R, grid, d)
        first, first_norms = newton.newton(B_all, s_init, dict(opts, max_iter=1))
        if len(first_norms) == 1:  # s0 already solves the problem
            return 0, float(first_norms[0]), np.array(first[:d]).ravel()
        if not np.all(np.isfinite(np.array(first))):
            return 1, float("nan"), np.array(first[:d]).ravel()
        graph_lift = lifting.best_graph_lift(ode, R, tp[:-1], first, tp, d, parallel=False)
        grid["lift"] = initialization.convert_lifting(graph_lift, tp)
        B = create_bvp.create_bvp(ode, R, grid, d)
        x, f = newton.newton(B, initialization.select_states(first, d, grid["lift"]),
                             dict(opts, max_iter=max_iter - 1))
        return len(f), float(f[-1]), np.array(x[:d]).ravel()

    if method == "heur_auto":
        start_vals = initialization.initialize_lin(init, {"time": tp})  # s0 at every node
        heur_lift = lifting.best_graph_lift(ode, R, tp, start_vals, tp, d, parallel=False)
        lift = initialization.convert_lifting(heur_lift, tp)
        s_best = initialization.select_states(start_vals, d, lift)
        f, s = newton.auto_lifted_newton(problem, lift, s_best,
                                         dict(opts, plot=False, return_state=True))
        return len(f) - 1, float(f[-1]), np.array(s[:d]).ravel()

    if method == "dp_fsinit":
        # no lifting and no states given: auto_lifted_newton starts from FSInit of s0
        f, s = newton.auto_lifted_newton(problem, None, None,
                                         dict(opts, plot=False, return_state=True))
        return len(f) - 1, float(f[-1]), np.array(s[:d]).ravel()

    raise ValueError(method)


def init_worker(plugin, int_tol):
    """Worker initializer: use_integrator, then one small solve with each code path, so that
    the one-time cost of a fresh process (imports, loading CasADi plugins, about 1 s) is not
    charged to the wall time of the first method of the worker's first task."""
    use_integrator(plugin, int_tol)
    problem = make_problem({"x_dim": 5, "F": 8.0, "T": 0.2, "kappa": 1.0, "eps": 1.0,
                            "periods": 1, "num_lifts": 2, "seed": 0}, 0.1, 0)
    with np.errstate(all="ignore"):
        for method in ("single", "multiple", "graph", "heur_auto", "dp_fsinit"):
            try:
                run_method(problem, method, 1e-8, 3)
            except RuntimeError:
                pass


def run_task(task):
    """One (configuration, radius, direction): all requested methods. Top-level function
    with plain arguments, so it also works with the 'spawn' start method (macOS)."""
    (sweep, name, kwargs, radius, direction, methods, tol, max_iter, root_tol,
     condensing, segment_jacobian) = task
    problem = make_problem(kwargs, radius, direction)
    x_ref0 = problem.get_reference_solution()[0]
    rows = []
    for method in methods:
        t0 = time.perf_counter()
        try:
            with np.errstate(all="ignore"):
                info = {}
                iters, res, s0 = run_method(problem, method, tol, max_iter, info, condensing,
                                               segment_jacobian)
            dist = float(np.linalg.norm(s0 - x_ref0) / np.linalg.norm(x_ref0))
            if not np.isfinite(res) or not np.isfinite(dist):
                status = "diverged"
            elif res <= tol:
                status = "converged"
            else:
                status = "max_iter"
        except RuntimeError:  # CasADi failure, e.g. in a linear solve
            iters, res, dist, status = -1, float("nan"), float("nan"), "error"
            info = {}
        root = ("ref" if dist <= root_tol else "other") if status == "converged" else ""
        rows.append({"sweep": sweep, "config": name, "x_dim": kwargs["x_dim"],
                     "F": kwargs["F"], "T": problem.T, "lyap_time": kwargs.get("lyap_times", ""),
                     "kappa": kwargs.get("kappa", ""), "eps": kwargs.get("eps", ""),
                     "periods": kwargs.get("periods", ""),
                     "radius": radius, "direction": direction, "method": method,
                     "status": status, "root": root, "iters": iters, "final_res": res,
                     "dist_to_ref": dist, "wall_time": time.perf_counter() - t0,
                     "switch_iter": info.get("switch_iter", ""),
                     "shrinks": info.get("shrinks", "")})
    return rows


# --- configuration table (lambda_max, condition numbers) -----------------------------------
def migrate_csv(path, fields):
    """Rewrite an existing csv file whose header differs from `fields` (older file without
    some columns, e.g. kappa / eps): missing columns are added empty."""
    if not os.path.exists(path):
        return
    with open(path) as fh:
        reader = csv.DictReader(fh)
        header, rows = reader.fieldnames, list(reader)
    if header and header != fields:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


def write_configs(configs, path):
    """One row per (sweep, configuration): a configuration that belongs to several sweeps
    is listed under each of them (write_summary uses this membership), but its data is
    computed only once."""
    done, known = set(), {}
    migrate_csv(path, CONFIG_FIELDS)
    if os.path.exists(path):
        with open(path) as fh:
            for r in csv.DictReader(fh):
                done.add((r["sweep"], r["config"]))
                known[r["config"]] = r
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CONFIG_FIELDS)
        if new:
            w.writeheader()
        for sweep, name, kwargs in configs:
            if (sweep, name) in done:
                continue
            if name not in known:
                p = make_problem(kwargs)
                lam = p.lyapunov_exponent()
                N = len(p.time_points()) - 1
                known[name] = {"x_dim": p.x_dim, "F": p.F, "T": p.T, "lambda_max": lam,
                               "lyap_time": lam * p.T, "cond_single": p.jacobian_condition(),
                               "cond_full": p.jacobian_condition([1] * (N + 1)),
                               "kappa": "" if p.kappa is None else p.kappa,
                               "eps": "" if p.kappa is None else p.eps,
                               "periods": "" if p.kappa is None else p.periods,
                               "lyap_stretch": lam * p.max_pseudo_time()}
            row = {k: known[name][k] for k in CONFIG_FIELDS[2:]}
            row.update(sweep=sweep, config=name)
            w.writerow(row)
            fh.flush()
            print("%-8s %-16s T = %.3f  lambda_max = %.3f  lambda_max*max|A| = %.2f  "
                  "cond = %.2e / %.2e" % (sweep, name, float(row["T"]), float(row["lambda_max"]),
                                         float(row["lyap_stretch"]), float(row["cond_single"]),
                                         float(row["cond_full"])))


# --- summary -------------------------------------------------------------------------------
def write_summary(out_dir):
    with open(os.path.join(out_dir, "runs.csv")) as fh:
        runs = list(csv.DictReader(fh))
    # sweep membership: from configs.csv (a configuration shared by several sweeps is run
    # once, its runs are stored under the first sweep only), else from the runs themselves
    members = [(r["sweep"], r["config"]) for r in runs]
    cond = {}
    cpath = os.path.join(out_dir, "configs.csv")
    if os.path.exists(cpath):
        with open(cpath) as fh:
            crows = list(csv.DictReader(fh))
        cond = {r["config"]: r for r in crows}
        members = [(r["sweep"], r["config"]) for r in crows] + members
    members = list(dict.fromkeys(members))

    # group runs by configuration; a run that is in the file twice counts once
    groups, seen = defaultdict(list), set()
    for r in runs:
        key = (r["config"], float(r["radius"]), int(r["direction"]), r["method"])
        if key in seen:
            continue
        seen.add(key)
        groups[(r["config"], float(r["radius"]), r["method"])].append(r)
    run_configs = {k[0] for k in groups}
    sweeps = list(dict.fromkeys(s for s, _ in members))
    lines = ["Lorenz-96 benchmark: success = converged to x_ref (other = converged to another "
             "root), it = mean iterations of the successful runs", ""]
    for sweep in sweeps:
        lines.append("=== sweep: %s ===" % sweep)
        configs = [c for s, c in members if s == sweep and c in run_configs]
        for name in configs:
            c = cond.get(name)
            head = name
            if c:
                stretch = float(c.get("lyap_stretch") or c["lyap_time"])
                head += ("  (T = %.3f, lambda_max*max|A| = %.2f, cond single = %.2e, "
                         "full = %.2e)" % (float(c["T"]), stretch, float(c["cond_single"]),
                                           float(c["cond_full"])))
            lines.append(head)
            lines.append("  %8s" % "radius" + "".join("  %-28s" % LABELS[m] for m in METHODS))
            radii = sorted({k[1] for k in groups if k[0] == name})
            for rad in radii:
                cells = []
                for m in METHODS:
                    g = groups.get((name, rad, m), [])
                    if not g:
                        cells.append("  %-28s" % "-")
                        continue
                    ok = [r for r in g if r["root"] == "ref"]
                    other = sum(r["root"] == "other" for r in g)
                    it = np.mean([int(r["iters"]) for r in ok]) if ok else float("nan")
                    cells.append("  %-28s" % ("%3d%% (other %2d%%) it %5.1f"
                                              % (round(100 * len(ok) / len(g)),
                                                 round(100 * other / len(g)), it)))
                lines.append("  %8g" % rad + "".join(cells))
            lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


# --- main ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweeps", nargs="+", default=["dim", "lyap", "forcing", "reverse"],
                    choices=["dim", "lyap", "forcing", "reverse"])
    ap.add_argument("--dims", type=int, nargs="+", default=list(range(10, 101, 10)))
    ap.add_argument("--lyap-times", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--forcings", type=float, nargs="+", default=[1.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    ap.add_argument("--n", type=int, default=40,
                    help="n_y of the lyap, forcing and reverse sweeps")
    ap.add_argument("--F", type=float, default=8.0, help="F of the dim, lyap and reverse sweeps")
    ap.add_argument("--lyap-time", type=float, default=2.0,
                    help="lambda_max * T of the dim sweep")
    ap.add_argument("--T", type=float, default=1.0,
                    help="horizon of the forcing and reverse sweeps")
    ap.add_argument("--kappas", type=float, nargs="+", default=[2.0, 4.0, 6.0, 8.0],
                    help="amplitudes kappa of a(t) in the reverse sweep")
    ap.add_argument("--periods", type=int, nargs="+", default=[1],
                    help="numbers m of forward-backward cycles in the reverse sweep")
    ap.add_argument("--reverse-dims", type=int, nargs="+", default=None,
                    help="n_y of the reverse sweep (default: --n)")
    ap.add_argument("--epsilons", type=float, nargs="+", default=[0.0, 0.05, 0.2],
                    help="offsets eps of a(t) in the reverse sweep")
    ap.add_argument("--radii", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--dirs", type=int, default=10, help="random directions per radius")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--num-lifts", type=int, default=10, help="shooting intervals N")
    ap.add_argument("--seed", type=int, default=0, help="seed for the choice of x_ref(0)")
    ap.add_argument("--tol", type=float, default=1e-8, help="residual tolerance")
    ap.add_argument("--max-iter", type=int, default=50, help="same limit for every method")
    ap.add_argument("--root-tol", type=float, default=1e-6,
                    help="relative distance to x_ref(0) below which a root counts as x_ref")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--integrator", choices=["rk", "cvodes"], default="rk",
                    help="ODE integrator: CasADi's fixed-step RK4 ('rk', 20 steps per "
                         "interval) or adaptive 'cvodes' (see use_integrator)")
    ap.add_argument("--linear-solve", choices=["condensed", "dense"], default="condensed",
                    help="solve the Newton systems by condensing (utils.newton."
                         "solve_condensed) or by a dense LU of the full lifted system")
    ap.add_argument("--jacobian", choices=["segment", "full"], default="segment",
                    help="assemble the Jacobians from the stretch sensitivities (utils."
                         "create_bvp.segment_jacobian) or differentiate the residual as a "
                         "whole (cs.jacobian; needs 2 x_dim directions once a node is lifted)")
    ap.add_argument("--int-tol", type=float, default=1e-10,
                    help="abstol = reltol of cvodes")
    ap.add_argument("--out", default=None,
                    help="output directory (default: results/lorenz96_benchmark, with suffix "
                         "_cvodes for --integrator cvodes)")
    ap.add_argument("--summary", action="store_true", help="only write summary.txt")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                "lorenz96_benchmark"
                                + ("" if args.integrator == "rk" else "_" + args.integrator))
    use_integrator(args.integrator, args.int_tol)

    os.makedirs(args.out, exist_ok=True)
    if args.summary:
        write_summary(args.out)
        return

    configs = configurations(args)
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump({k: v for k, v in vars(args).items() if k != "summary"}, fh, indent=2)
    print("configurations:")
    write_configs(configs, os.path.join(args.out, "configs.csv"))

    # skip runs that are already complete
    runs_path = os.path.join(args.out, "runs.csv")
    done = set()
    if os.path.exists(runs_path):
        with open(runs_path) as fh:
            done = {(r["config"], float(r["radius"]), int(r["direction"]), r["method"])
                    for r in csv.DictReader(fh)}
    tasks, scheduled = [], set()
    for sweep, name, kwargs in configs:
        if name in scheduled:  # configuration shared by several sweeps: run it only once
            continue
        scheduled.add(name)
        for rad in args.radii:
            for j in range(args.dirs):
                todo = [m for m in args.methods if (name, rad, j, m) not in done]
                if todo:
                    tasks.append((sweep, name, kwargs, rad, j, todo, args.tol, args.max_iter,
                                  args.root_tol, args.linear_solve == "condensed",
                                  args.jacobian == "segment"))
    print("%d tasks (configuration x radius x direction) to run on %d workers"
          % (len(tasks), args.workers))

    new = not os.path.exists(runs_path)
    migrate_csv(runs_path, CSV_FIELDS)  # older runs.csv without some columns: add them empty
    t_start = time.time()
    with open(runs_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                 initargs=(args.integrator, args.int_tol)) as ex:
            futures = [ex.submit(run_task, t) for t in tasks]
            for k, fut in enumerate(as_completed(futures), 1):
                rows = fut.result()
                w.writerows(rows)
                fh.flush()
                r0 = rows[0]
                print("[%d/%d, %.0fs] %s r=%g dir=%d: %s" % (
                    k, len(tasks), time.time() - t_start, r0["config"], r0["radius"],
                    r0["direction"], ", ".join("%s %s%s" % (r["method"], r["status"],
                                                          "/" + r["root"] if r["root"] else "")
                                               for r in rows)))
    write_summary(args.out)


if __name__ == "__main__":
    main()
