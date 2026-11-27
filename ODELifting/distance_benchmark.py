"""Distance-based benchmark for lifted quasi-Newton methods on the ODE BVPs T19-T33.

For every problem we compute a reference solution x*, draw random unit directions u_j
(fixed seed, the same directions for every radius and every method), and start all
methods from

    x0 = x* + r * D * u_j,     D = I (default; --scaling solution uses D = diag(max(|x*_i|, 1)))

for a list of radii r. For every run we record whether it converged (and to which root),
the number of iterations, and the cost in ODE segment integrations and exact Jacobian
evaluations. The plot mode shows success rate and cost as functions of r.

Methods (one ingredient changes at a time):
    broyden          unlifted Broyden, exact initial Jacobian at x0
    lift_once_dense  lifting chosen once by the DP after one exact Newton step on the
                     full lifting (as in qn_benchmark.py), then dense Broyden
    lift_once_block  same lifting, block-wise Broyden
    ms_block         full multiple shooting (lifted at every node), block-wise Broyden, FSInit
    ms_block_custom  full multiple shooting, block-wise Broyden, custom initialization
    ms_dense         full multiple shooting, dense Broyden, FSInit (differs from ms_block only
                     in the update)
    ms_dense_custom  full multiple shooting, dense Broyden, custom initialization
    alg4             Algorithm 4 (DP lifting in every iteration), FSInit
    alg4_custom      Algorithm 4, custom initialization

FSInit: all nodes computed by forward integration from x0.
Custom initialization (Remark "Better initialization"): candidates x0 at every node,
lifting and states chosen by the DP (Algorithm 1), remaining nodes via FSInit.

Cost model: one "segment" is one integration of the ODE over one shooting interval
[t_k, t_{k+1}] with the same fixed-step CasADi 'rk' integrator as utils/create_bvp.py.
Evaluating G for any lifting costs N segments; one DP call costs N(N+1)/2 segments
(forward integration from every candidate to the end of the horizon). The residual
after the DP is assembled from these trajectories without further integrations.
Exact Jacobians are counted separately (jac_evals).

Usage:
    python distance_benchmark.py --check                      # consistency checks vs utils/
    python distance_benchmark.py --problems 19 20 --dirs 4    # small run
    python distance_benchmark.py                              # full run (T19-T33)
    python distance_benchmark.py --plot                       # figures + summary table
Runs are appended to the CSV file; rerunning skips (problem, radius, direction) triples
that are already complete, so an interrupted run can simply be restarted.
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import casadi as cs
import numpy as np

import utils.create_bvp as create_bvp
import utils.get_problem as get_problem
import utils.newton as newton

METHODS = ["broyden", "lift_once_dense", "lift_once_block", "ms_block", "ms_block_custom",
           "alg4", "alg4_custom", "ms_dense", "ms_dense_custom"]
CSV_FIELDS = ["problem", "radius", "direction", "method", "status", "root", "iters",
              "final_res", "dist_to_ref", "seg_evals", "jac_evals", "wall_time", "x0"]
INT_OPTS = {"show_eval_warnings": False, "common_options": {"show_eval_warnings": False}}


def integrator_options(plugin, int_tol):
    """Complete integrator options: 'rk' is CasADi's fixed-step RK4 (default 20 steps per
    interval); 'cvodes' is adaptive (BDF) with absolute and relative tolerance int_tol (it
    rejects common_options.show_eval_warnings)."""
    if plugin == "cvodes":
        return {"show_eval_warnings": False, "abstol": int_tol, "reltol": int_tol}
    return INT_OPTS


def _sq(v):
    """Squared Euclidean norm; NaN is mapped to inf (as in utils/lifting.py)."""
    val = float(np.dot(v, v))
    return np.inf if np.isnan(val) else val


class BVPSetup:
    """Problem data, cached segment integrators, and cost counters."""

    def __init__(self, p, num_lifts, plugin="rk", int_tol=1e-12, end_lift=True,
                 segment_jacobian=False):
        """end_lift=False: the end point t_N is never lifted and is no DP candidate (as in
        benchmark.py and utils.newton.auto_lifted_newton); the full lifting is then
        [1] * N + [0] and all state vectors of the full lifting have N blocks.
        segment_jacobian=True: exact Jacobians via create_bvp.segment_jacobian (same matrix,
        cheaper to evaluate) instead of cs.jacobian of G as a whole."""
        self.plugin, self.int_opts = plugin, integrator_options(plugin, int_tol)
        prob = get_problem.get_problem(p)
        self.name = "T" + str(p)
        self.ode, self.R = prob.get_ode(), prob.get_boundary_fct()
        init = prob.get_init()
        self.d = init["s_dim"]
        self.s_start = np.array(init["s_start"]).ravel()
        min_t, max_t, _ = prob.get_grid_details()
        self.N = num_lifts
        # same grid formula as qn_benchmark.py and utils/quasi_newton.py
        self.time = [min_t + (max_t - min_t) * i / num_lifts for i in range(num_lifts + 1)]
        x = cs.MX.sym("x", self.d)
        self.seg = []
        for k in range(self.N):
            Ik = cs.integrator("I" + str(k), plugin, self.ode, self.time[k], self.time[k + 1],
                               self.int_opts)
            self.seg.append(cs.Function("f" + str(k), [x], [Ik(x0=x)["xf"]]))
        self._jac = {}
        self.end_lift, self.segment_jacobian = end_lift, segment_jacobian
        self.nc = self.N + 1 if end_lift else self.N  # number of candidate nodes
        self.full = tuple([1] * self.nc + [0] * (self.N + 1 - self.nc))
        self.unlifted = tuple([1] + [0] * self.N)
        self.reset()

    def reset(self):
        self.nseg, self.njac = 0, 0

    # --- elementary evaluations -------------------------------------------------------
    def f(self, k, s):
        """One segment integration. A failed integration (cvodes raises, e.g. on blow-up)
        is returned as NaN, which is what the fixed-step 'rk' produces in that case."""
        self.nseg += 1
        try:
            return np.array(self.seg[k](s)).ravel()
        except RuntimeError:
            return np.full(self.d, np.nan)

    def Rv(self, a, b):
        return np.array(self.R(a, b)).ravel()

    def propagate(self, c, j):
        """Values at nodes j..N obtained by integrating from c at node j."""
        out = [np.asarray(c, dtype=float)]
        for k in range(j, self.N):
            out.append(self.f(k, out[-1]))
        return out

    def G(self, s, lift):
        """Lifted residual, identical to create_bvp.create_bvp(..., lift)."""
        blocks = np.reshape(s, (-1, self.d))
        rows, p, cur = [], 0, blocks[0]
        for k in range(self.N):
            nxt = self.f(k, cur)
            if lift[k + 1]:
                p += 1
                rows.append(nxt - blocks[p])
                cur = blocks[p]
            else:
                cur = nxt
        rows.append(self.Rv(blocks[0], cur))
        return np.concatenate(rows)

    def jac(self, s, lift):
        """Exact Jacobian of the lifted residual (CasADi AD through create_bvp)."""
        lift = tuple(lift)
        if lift not in self._jac:
            G = self.bvp(lift)
            if self.segment_jacobian:
                self._jac[lift] = create_bvp.jacobian_function(G)
            else:
                S = cs.MX.sym("S", G.size1_in(0))
                self._jac[lift] = cs.Function("J", [S], [cs.jacobian(G(S), S)])
        self.njac += 1
        try:
            return np.array(cs.DM(self._jac[lift](s)))
        except RuntimeError:  # failed integration, see f()
            n = len(s)
            return np.full((n, n), np.nan)

    def bvp(self, lift):
        """create_bvp residual for this lifting, with this setup's integrator."""
        return create_bvp.create_bvp(self.ode, self.R, {"time": self.time, "lift": list(lift)},
                                     self.d, self.plugin, self.int_opts)

    # --- initializations and the DP (Algorithm 1) ---------------------------------------
    def fsinit(self, x0):
        return np.concatenate(self.propagate(x0, 0)[:self.nc])

    def pad(self, cand):
        """Candidates as an (N + 1) x d array; without end lifting the missing candidate at
        t_N is NaN, so lifting there costs inf and is never chosen."""
        c = np.reshape(cand, (self.nc, self.d))
        if self.nc == self.N:
            c = np.vstack([c, np.full((1, self.d), np.nan)])
        return c

    def unpad(self, lift, s_full, rows, cost):
        """Drop the end node t_N (never lifted, its matching row is zero) if not end_lift."""
        if self.nc == self.N:
            s_full = s_full[:-self.d]
            rows = np.concatenate([rows[:-2 * self.d], rows[-self.d:]])
        return lift, s_full, rows, cost

    def dp(self, cand):
        """Algorithm 1 with one new candidate cand[k] per node (Algorithms 3/4).

        Returns the lifting mask, the full state vector (FSInit between lifted nodes),
        the full-lifting residual G(s) assembled from the trajectories, and the optimal
        cost ||G_I(s_I)||^2.
        """
        N = self.N
        c = self.pad(cand)
        traj = [self.propagate(c[j], j) if j < self.nc else [c[j]]
                for j in range(N + 1)]  # traj[j][k - j]: node k
        V = np.full((N + 1, N + 1), np.inf)
        jump = np.zeros((N + 1, N + 1), dtype=bool)
        for j in range(N + 1):
            V[N, j] = _sq(self.Rv(c[0], traj[j][N - j]))
        for k in range(N - 1, -1, -1):
            for j in range(k + 1):
                stay = V[k + 1, j]
                lifted = V[k + 1, k + 1] + _sq(traj[j][k + 1 - j] - c[k + 1])
                if lifted < stay:
                    V[k, j], jump[k, j] = lifted, True
                else:
                    V[k, j] = stay
        lift, j = [1] + [0] * N, 0
        s_full, rows = [c[0]], []
        for k in range(N):
            if jump[k, j]:
                lift[k + 1] = 1
                rows.append(traj[j][k + 1 - j] - c[k + 1])
                j = k + 1
            else:
                rows.append(np.zeros(self.d))
            s_full.append(traj[j][k + 1 - j])
        rows.append(self.Rv(c[0], s_full[-1]))
        return self.unpad(tuple(lift), np.concatenate(s_full), np.concatenate(rows), V[0, 0])

    def custom_init(self, x0):
        lift, s, g, _ = self.dp(np.tile(x0, self.nc))
        return s, g


def dp_keep(B, cand, keep):
    """Algorithm 1 restricted to liftings that contain the lifting keep.

    Same DP as BVPSetup.dp (one candidate cand[k] per node), but every
    node k with keep[k] = 1 is lifted (its value is cand[k]); the DP only decides which other
    nodes to add. A trajectory started at node j is integrated only up to the next node of
    keep, since the forced jump there makes later values irrelevant. keep = B.unlifted
    reproduces B.dp; keep = B.full gives s = cand and the full-lifting residual G(cand).
    Returns (lift, s, G(s) for the full lifting, optimal cost) as B.dp.
    """
    N, d = B.N, B.d
    c = B.pad(cand)
    nxt = [N + 1] * (N + 1)  # nxt[j]: first node m > j with keep[m] (N + 1 if none)
    for j in range(N - 1, -1, -1):
        nxt[j] = j + 1 if keep[j + 1] else nxt[j + 1]
    traj = []  # traj[j][k - j]: node k, for j <= k <= min(nxt[j], N)
    for j in range(N + 1):
        out = [np.asarray(c[j], dtype=float)]
        for k in range(j, min(nxt[j], N)):
            out.append(B.f(k, out[-1]))
        traj.append(out)
    V = np.full((N + 1, N + 1), np.inf)  # inf also marks states that skip a kept node
    jump = np.zeros((N + 1, N + 1), dtype=bool)
    for j in range(N + 1):
        if nxt[j] > N:
            V[N, j] = _sq(B.Rv(c[0], traj[j][N - j]))
    for k in range(N - 1, -1, -1):
        for j in range(k + 1):
            if nxt[j] <= k:  # infeasible: a kept node in (j, k] was not lifted
                continue
            lifted = V[k + 1, k + 1] + _sq(traj[j][k + 1 - j] - c[k + 1])
            if keep[k + 1]:
                V[k, j], jump[k, j] = lifted, True
            elif lifted < V[k + 1, j]:
                V[k, j], jump[k, j] = lifted, True
            else:
                V[k, j] = V[k + 1, j]
    lift, j = [1] + [0] * N, 0
    s_full, rows = [c[0]], []
    for k in range(N):
        if jump[k, j]:
            lift[k + 1] = 1
            rows.append(traj[j][k + 1 - j] - c[k + 1])
            j = k + 1
        else:
            rows.append(np.zeros(d))
        s_full.append(traj[j][k + 1 - j])
    rows.append(B.Rv(c[0], s_full[-1]))
    return B.unpad(tuple(lift), np.concatenate(s_full), np.concatenate(rows), V[0, 0])


def growing_post(B, lift0):
    """post for the growing-lifting methods: dp_keep with the current lifting, which
    therefore only grows."""
    state = {"lift": tuple(lift0)}

    def post(z):
        lift, s, y, _ = dp_keep(B, z, state["lift"])
        state["lift"] = lift
        return s, y
    return post


# --- quasi-Newton updates (numpy ports of utils/qn_updates.py) -------------------------
def dense_update(J, dx, dy, d=None):
    nrm = float(dx @ dx)
    if nrm == 0.0:
        return J
    return J + np.outer(dy - J @ dx, dx) / nrm


def block_update(J, dx, dy, d):
    """Port of qn_updates.blockwise_broyden for the block structure of create_bvp."""
    m = dx.size // d
    if m == 1:
        return dense_update(J, dx, dy)
    J = J.copy()
    for i in range(m - 1):
        a, b = i * d, (i + 1) * d
        J[a:b, a:b] = dense_update(J[a:b, a:b], dx[a:b], dy[a:b] + dx[b:b + d])
    comb = np.hstack([J[-d:, :d], J[-d:, -d:]])
    comb = dense_update(comb, np.concatenate([dx[:d], dx[-d:]]), dy[-d:])
    J[-d:, :d], J[-d:, -d:] = comb[:, :d], comb[:, d:]
    return J


def select(s, lift, d):
    idx = [i for i, l in enumerate(lift) if l or i == 0]
    return np.reshape(s, (-1, d))[idx].ravel()


# --- solver loop and methods -------------------------------------------------------------
def iterate(s, y, J, update, post, d, tol, max_iter):
    """Broyden-type iteration; post maps s + ds to (s_new, G(s_new))."""
    it = 0
    while np.all(np.isfinite(y)) and np.linalg.norm(y) > tol and it < max_iter:
        ds = -np.linalg.solve(J, y)
        s_new, y_new = post(s + ds)
        J = update(J, s_new - s, y_new - y, d)
        s, y, it = s_new, y_new, it + 1
    return s, y, it


def run_method(B, method, x0, tol, max_iter):
    d, full = B.d, B.full
    if method == "broyden":
        lift = B.unlifted
        s, y, J, upd = x0, B.G(x0, lift), B.jac(x0, lift), dense_update
    elif method.startswith("lift_once"):
        s_fs = B.fsinit(x0)
        g = B.G(s_fs, full)
        ds = -np.linalg.solve(B.jac(s_fs, full), g)
        lift, _, _, _ = B.dp(s_fs + ds)
        s = select(s_fs, lift, d)
        y, J = B.G(s, lift), B.jac(s, lift)
        upd = dense_update if method.endswith("dense") else block_update
    elif method.startswith("ms_"):
        lift = full
        if method.endswith("custom"):
            s, y = B.custom_init(x0)
        else:
            s = B.fsinit(x0)
            y = B.G(s, full)
        J = B.jac(s, full)
        upd = dense_update if method.startswith("ms_dense") else block_update
    elif method.startswith("alg4"):
        if method.endswith("custom"):
            s, y = B.custom_init(x0)
        else:
            s = B.fsinit(x0)
            y = B.G(s, full)
        J = B.jac(s, full)
        s, y, it = iterate(s, y, J, block_update, lambda z: B.dp(z)[1:3], d, tol, max_iter)
        return s, y, it
    else:
        raise ValueError(method)
    return iterate(s, y, J, upd, lambda z: (z, B.G(z, lift)), d, tol, max_iter)


# --- reference solutions ---------------------------------------------------------------
def reference_solution(p, num_lifts, plugin="rk", int_tol=1e-12, x_init=None, setup_kw=None):
    """Solve the BVP with exact Newton from the problem's default start point.

    Tries unlifted Newton, then full multiple shooting with FSInit and with custom
    initialization, and finally polishes the result with unlifted Newton.
    With x_init (the reference of another discretization of the same problem) the root is
    first sought by unlifted Newton from x_init and accepted only if it stays close
    (scaled distance <= 1e-3), so that both discretizations use the same root.
    """
    B = BVPSetup(p, num_lifts, plugin, int_tol, **(setup_kw or {}))
    G_def, G_full = B.bvp(B.unlifted), B.bvp(B.full)
    x_start = B.s_start
    if x_init is not None:
        try:
            with np.errstate(all="ignore"):
                x, _ = newton.newton(G_def, cs.DM(x_init), {"TOL": 1e-12, "max_iter": 50})
            x = np.array(x).ravel()
            res = float(np.linalg.norm(np.array(G_def(x)).ravel()))
            shift = float(np.max(np.abs(x - x_init) / np.maximum(np.abs(x_init), 1.0)))
            if np.isfinite(res) and res <= 1e-9 and shift <= 1e-3:
                return {"x_star": x.tolist(), "residual": res, "found_by": "polished",
                        "shift": shift}
        except Exception:
            pass
    starts = [("unlifted", G_def, x_start),
              ("ms_fsinit", G_full, B.fsinit(x_start)),
              ("ms_custom", G_full, B.custom_init(x_start)[0])]
    for label, G, s0 in starts:
        try:
            with np.errstate(all="ignore"):
                s, _ = newton.newton(G, cs.DM(s0), {"TOL": 1e-12, "max_iter": 200})
                x = np.array(s).ravel()[:B.d]
                x, _ = newton.newton(G_def, cs.DM(x), {"TOL": 1e-12, "max_iter": 50})
                x = np.array(x).ravel()
                res = float(np.linalg.norm(np.array(G_def(x)).ravel()))
        except Exception:
            continue
        if np.isfinite(res) and res <= 1e-9:
            return {"x_star": x.tolist(), "residual": res, "found_by": label}
    return None


def load_references(problems, num_lifts, path, workers, plugin="rk", int_tol=1e-12,
                    init_path=None, setup_kw=None):
    """Reference solutions per problem, cached in path; init_path: see reference_solution."""
    refs = {}
    if os.path.exists(path):
        with open(path) as fh:
            refs = json.load(fh)
    missing = [p for p in problems if str(p) not in refs]
    init = {}
    if init_path:
        with open(init_path) as fh:
            init = {k: np.array(v["x_star"]) for k, v in json.load(fh).items() if v}
    if missing:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(reference_solution, p, num_lifts, plugin, int_tol,
                              init.get(str(p)), setup_kw): p for p in missing}
            for fut in as_completed(futs):
                p = futs[fut]
                refs[str(p)] = fut.result()
                print("T%d reference: %s" % (p, refs[str(p)]), flush=True)
        with open(path, "w") as fh:
            json.dump(refs, fh, indent=1)
    return refs


# --- workers -----------------------------------------------------------------------------
_setups = {}


def _run_task(task):
    (p, r, j, x0, x_star, scale, methods, num_lifts, tol, max_iter, root_tol, runner,
     plugin, int_tol, setup_kw) = task
    if plugin != "rk" and not _setups:  # SUNDIALS prints failed steps to stderr (fd 2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
    if p not in _setups:
        _setups[p] = BVPSetup(p, num_lifts, plugin, int_tol, **setup_kw)
    B = _setups[p]
    rows = []
    for method in methods:
        B.reset()
        t0 = time.perf_counter()
        status, it, res, dist, root = "error", 0, np.nan, np.nan, ""
        try:
            with np.errstate(all="ignore"):
                s, y, it = runner(B, method, np.array(x0), tol, max_iter)
            res = float(np.linalg.norm(y))
            if not np.isfinite(res):
                status = "diverged"
            elif res <= tol:
                status = "converged"
                dist = float(np.linalg.norm((s[:B.d] - x_star) / scale))
                root = "ref" if dist <= root_tol else "other"
            else:
                status = "maxiter"
        except np.linalg.LinAlgError:
            status = "singular"
        except Exception as e:  # noqa: BLE001 -- recorded, never silently dropped
            status = "error:" + type(e).__name__
        rows.append({"problem": "T" + str(p), "radius": r, "direction": j, "method": method,
                     "status": status, "root": root, "iters": it, "final_res": res,
                     "dist_to_ref": dist, "seg_evals": B.nseg, "jac_evals": B.njac,
                     "wall_time": time.perf_counter() - t0, "x0": json.dumps(list(x0))})
    return rows


def setup_kwargs(args):
    """BVPSetup options from args; empty (BVPSetup defaults) if args does not define them,
    so the config of runs without these options is unchanged."""
    kw = {}
    if hasattr(args, "end_lift"):
        kw["end_lift"] = bool(args.end_lift)
    if hasattr(args, "segment_jacobian"):
        kw["segment_jacobian"] = bool(args.segment_jacobian)
    return kw


def run_benchmark(args, runner=run_method):
    """runner(B, method, x0, tol, max_iter) -> (s, G(s), iterations); module-level (pickled)."""
    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, "runs.csv")
    # the resume logic must never mix runs with different discretizations in one directory
    config = {"num_lifts": args.num_lifts, "integrator": args.integrator}
    if args.integrator != "rk":
        config["int_tol"] = args.int_tol
    setup_kw = setup_kwargs(args)
    config.update(setup_kw)  # only present for runners with these options
    cfg_path = os.path.join(args.outdir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            old = json.load(fh)
        if old != config:
            raise SystemExit("%s was created with %s, not %s" % (args.outdir, old, config))
    else:
        with open(cfg_path, "w") as fh:
            json.dump(config, fh)
    refs = load_references(args.problems, args.num_lifts,
                           os.path.join(args.outdir, "reference_solutions.json"), args.workers,
                           args.integrator, args.int_tol, args.ref_init, setup_kw)

    done = set()  # (problem, radius, direction, method) already in the CSV
    if os.path.exists(csv_path):
        with open(csv_path) as fh:
            done = {(row["problem"], float(row["radius"]), int(row["direction"]),
                     row["method"]) for row in csv.DictReader(fh)}

    tasks = []
    for p in args.problems:
        ref = refs.get(str(p))
        if ref is None:
            print("T%d: no reference solution found, skipped" % p)
            continue
        x_star = np.array(ref["x_star"])
        scale = np.maximum(np.abs(x_star), 1.0) if args.scaling == "solution" \
            else np.ones_like(x_star)
        rng = np.random.default_rng(args.seed + p)
        U = rng.normal(size=(args.dirs, x_star.size))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        for r in args.radii:
            for j in range(args.dirs):
                todo = [m for m in args.methods
                        if ("T" + str(p), float(r), j, m) not in done]
                if not todo:
                    continue
                x0 = x_star + r * scale * U[j]
                tasks.append((p, float(r), j, x0.tolist(), x_star, scale, todo,
                              args.num_lifts, args.tol, args.max_iter, args.root_tol, runner,
                              args.integrator, args.int_tol, setup_kw))
    print("%d start points to run (%d runs already done)" % (len(tasks), len(done)),
          flush=True)

    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as fh, \
            ProcessPoolExecutor(max_workers=args.workers) as ex:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        futs = [ex.submit(_run_task, t) for t in tasks]
        for n, fut in enumerate(as_completed(futs), 1):
            rows = fut.result()
            writer.writerows(rows)
            fh.flush()
            if n % 10 == 0 or n == len(futs):
                print("%d/%d start points done" % (n, len(futs)), flush=True)


# --- consistency checks against utils/ (tier 1) -----------------------------------------
def run_checks(args):
    import utils.lifting as lifting
    import utils.qn_updates as qn_updates
    import utils.quasi_newton as qn
    import utils.initialization as initialization

    rng = np.random.default_rng(0)
    ok = True

    def rel_err(a, b):
        """Relative error; identical non-finite patterns count as agreement."""
        a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
        fa, fb = np.isfinite(a), np.isfinite(b)
        if np.any(fa != fb):
            return np.inf
        if not np.any(fa):
            return 0.0
        return float(np.max(np.abs(a[fa] - b[fa]) / np.maximum(1.0, np.abs(b[fa]))))

    def report(name, err, tol):
        nonlocal ok
        passed = err <= tol
        ok &= passed
        print("  %-48s %.2e  %s" % (name, err, "PASS" if passed else "FAIL"))

    refs = {}
    ref_path = os.path.join(args.outdir, "reference_solutions.json")
    if os.path.exists(ref_path):
        with open(ref_path) as fh:
            refs = json.load(fh)

    rk_only = args.integrator == "rk"  # utils.lifting / utils.quasi_newton integrate with rk
    for p in args.problems:
        B = BVPSetup(p, args.num_lifts, args.integrator, args.int_tol)
        prob = get_problem.get_problem(p)
        starts = [("default start", B.s_start)]
        if refs.get(str(p)):
            x_star = np.array(refs[str(p)]["x_star"])
            u = rng.normal(size=x_star.size)
            starts.append(("x* + 0.5 D u", x_star + 0.5 * np.maximum(np.abs(x_star), 1.0)
                           * u / np.linalg.norm(u)))
        for label, x0 in starts:
            s_fs = B.fsinit(x0)
            finite = np.all(np.isfinite(s_fs))
            print("T%d (N = %d), %s%s" % (p, B.N, label,
                                          "" if finite else " [FSInit not finite]"))
            # (a) residual functions vs create_bvp
            for lift, name in [(B.unlifted, "unlifted"), (B.full, "full")]:
                G = B.bvp(lift)
                sl = select(s_fs, lift, B.d)
                sl = sl + 1e-2 * rng.normal(size=sl.size)
                try:
                    g_ref = np.array(G(sl)).ravel()
                except RuntimeError:  # cvodes failure: ours must be non-finite as well
                    report("G %s vs create_bvp (create_bvp raised)" % name,
                           0.0 if not np.all(np.isfinite(B.G(sl, lift))) else np.inf, 0.0)
                    continue
                report("G %s vs create_bvp" % name, rel_err(B.G(sl, lift), g_ref), 1e-10)
            # (b) DP vs utils.lifting.best_graph_lift (optimal cost)
            try:
                J = B.jac(s_fs, B.full)
                s_tmp = s_fs - np.linalg.solve(J, B.G(s_fs, B.full))
            except np.linalg.LinAlgError:
                print("  singular or non-finite Jacobian, DP and Alg. 4 checks skipped")
                continue
            lift, s_dp, g_dp, cost = B.dp(s_tmp)
            if rk_only:
                pts = lifting.best_graph_lift(B.ode, B.R, B.time, cs.DM(s_tmp), B.time, B.d,
                                              parallel=False)
                lift_u = tuple(initialization.convert_lifting(pts, B.time))
                cost_u = _sq(B.G(select(s_tmp, lift_u, B.d), lift_u))
                report("DP cost vs best_graph_lift", rel_err(cost, cost_u), 1e-8)
            g_ref = B.G(s_dp, B.full)
            if np.all(np.isfinite(g_dp)):
                report("DP residual assembly vs G", rel_err(g_dp, g_ref), 1e-10)
            else:  # both must flag divergence; entries may differ (0 vs inf - inf)
                report("DP residual assembly vs G (non-finite)",
                       0.0 if not np.all(np.isfinite(g_ref)) else np.inf, 0.0)
            # (c) block update vs qn_updates.blockwise_broyden
            n = s_fs.size
            Jr, dx, yo, yn = (rng.normal(size=(n, n)), rng.normal(size=n),
                              rng.normal(size=n), rng.normal(size=n))
            ref = np.array(qn_updates.blockwise_broyden(cs.DM(Jr), cs.DM(s_fs), cs.DM(dx),
                                                        cs.DM(yo), cs.DM(yn), B.d))
            report("block update vs blockwise_broyden",
                   rel_err(block_update(Jr, dx, yn - yo, B.d), ref), 1e-10)
            # (d) Algorithm 4 residual history vs utils.quasi_newton.auto_lifted_broyden_all
            if not rk_only:
                print("  utils/ comparisons (best_graph_lift, Alg. 4) skipped: they use rk")
                continue
            k_cmp = 3

            def upd(DG, x, dx, y_old, y_new):
                return qn_updates.blockwise_broyden(DG, x, dx, y_old, y_new, B.d)

            hist_u = [float(v) for v in qn.auto_lifted_broyden_all(
                prob, upd, s_init=cs.DM(s_fs),
                opts={"plot": False, "max_iter": k_cmp, "num_lifts": B.N, "TOL": 0.0})]
            s, y, J = s_fs, B.G(s_fs, B.full), B.jac(s_fs, B.full)
            hist = [np.linalg.norm(y)]
            for _ in range(k_cmp):
                if not np.all(np.isfinite(y)):
                    break
                ds = -np.linalg.solve(J, y)
                _, s_new, y_new, _ = B.dp(s + ds)
                J = block_update(J, s_new - s, y_new - y, B.d)
                s, y = s_new, y_new
                hist.append(np.linalg.norm(y))
            m = min(len(hist), len(hist_u))
            report("Alg. 4 residuals vs auto_lifted_broyden_all (%d it.)" % (m - 1),
                   rel_err(hist[:m], hist_u[:m]), 1e-6)
    print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
    return ok


# --- plots and summary -------------------------------------------------------------------
# fixed categorical order: a method keeps its color when methods are added (slot = METHODS index)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7",
          "#e34948", "#7a5c3e", "#0f9fb5", "#5f6b7a"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*", "h"]
STYLES = ["-", "--", "-.", ":", "--", "-.", "-", ":", "-", "--", ":"]
LABELS = {"broyden": "Broyden (unlifted)", "lift_once_dense": "lift once + dense",
          "lift_once_block": "lift once + block", "ms_block": "full MS + block",
          "ms_block_custom": "full MS + block + custom init.", "alg4": "Alg. 4",
          "alg4_custom": "Alg. 4 + custom init.", "ms_dense": "full MS + dense",
          "ms_dense_custom": "full MS + dense + custom init."}


def make_plots(args, order=METHODS, label_map=LABELS):
    """order fixes the color slot of each method; label_map maps method -> legend entry."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = os.path.join(args.outdir, "runs.csv")
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    methods = [m for m in order if any(r["method"] == m for r in rows)]
    problems = sorted({r["problem"] for r in rows}, key=lambda s: int(s[1:]))
    radii = sorted({float(r["radius"]) for r in rows})
    ncol_leg = legend_columns(methods, label_map)
    style = {m: dict(color=COLORS[i], marker=MARKERS[i], linestyle=STYLES[i], linewidth=2,
                     markersize=6, label=label_map[m]) for i, m in enumerate(order)}

    def stats(sub):
        succ = [r for r in sub if r["status"] == "converged"]
        rate = len(succ) / len(sub) if sub else np.nan
        seg = [float(r["seg_evals"]) for r in succ]
        its = [float(r["iters"]) for r in succ]
        q = lambda v, a: float(np.percentile(v, a)) if v else np.nan
        return rate, q(seg, 50), q(seg, 25), q(seg, 75), q(its, 50)

    table = {(m, pr, r): stats([x for x in rows if x["method"] == m and x["problem"] == pr
                                and float(x["radius"]) == r])
             for m in methods for pr in problems for r in radii}
    agg = {(m, r): stats([x for x in rows if x["method"] == m and float(x["radius"]) == r])
           for m in methods for r in radii}

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6})

    # Figure 1: success rate vs radius, one panel per problem
    ncol = min(4, len(problems))
    nrow = int(np.ceil(len(problems) / ncol))
    height = 2.5 * nrow + 0.9  # 0.9 in reserved for the legend
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * max(ncol, 3), height), sharex=True,
                             sharey=True, squeeze=False)
    for ax, pr in zip(axes.flat, problems):
        for m in methods:
            ax.plot(radii, [table[(m, pr, r)][0] for r in radii], **style[m])
        ax.set_xscale("log")
        ax.set_title(pr, fontsize=10)
        ax.set_ylim(-0.03, 1.03)
    for ax in axes.flat[len(problems):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("success rate")
    for i, ax in enumerate(axes.flat[:len(problems)]):
        if i + ncol >= len(problems):  # lowest visible panel in its column
            ax.set_xlabel("distance $r$ to $x^*$")
            ax.xaxis.set_tick_params(labelbottom=True)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol_leg, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / height))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, "success_vs_radius." + ext), dpi=200)
    plt.close(fig)

    # Figure 2: aggregate success rate and median cost (IQR band) vs radius
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in methods:
        ax1.plot(radii, [agg[(m, r)][0] for r in radii], **style[m])
        med = np.array([agg[(m, r)][1] for r in radii])
        lo = np.array([agg[(m, r)][2] for r in radii])
        hi = np.array([agg[(m, r)][3] for r in radii])
        ax2.plot(radii, med, **style[m])
        ax2.fill_between(radii, lo, hi, color=style[m]["color"], alpha=0.12, linewidth=0)
    ax1.set(xscale="log", ylim=(-0.03, 1.03), xlabel="distance $r$ to $x^*$",
            ylabel="success rate (all problems)")
    ax2.set(xscale="log", yscale="log", xlabel="distance $r$ to $x^*$",
            ylabel="segment integrations\n(median, IQR; successful runs)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol_leg, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, "aggregate_vs_radius." + ext), dpi=200)
    plt.close(fig)

    tex_path = write_tikz(args.outdir, methods, problems, radii, table, agg, order, label_map)
    print("TikZ figures written to " + tex_path)

    # text summary (table view of the figures)
    w = max(32, max(len(label_map[m]) for m in methods))
    lines = ["Aggregate over %s" % ", ".join(problems),
             "%-*s %8s %9s %11s %9s" % (w, "method", "radius", "success", "med. segs",
                                          "med. its")]
    for m in methods:
        for r in radii:
            rate, seg, _, _, its = agg[(m, r)]
            lines.append("%-*s %8.3g %8.0f%% %11.0f %9.0f" % (w, label_map[m], r, 100 * rate,
                                                              seg, its))
    status_count = {}
    for x in rows:
        status_count[(x["method"], x["status"])] = status_count.get(
            (x["method"], x["status"]), 0) + 1
    lines.append("")
    lines.append("Run outcomes per method: " + json.dumps(
        {m: {s: c for (mm, s), c in status_count.items() if mm == m} for m in methods}))
    other = sum(1 for x in rows if x["root"] == "other")
    lines.append("Converged to a root other than x*: %d of %d runs" % (other, len(rows)))
    lines += common_iteration_plots(plt, rows, methods, problems, radii, style, label_map,
                                    args.outdir)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as fh:
        fh.write(text + "\n")


# --- TikZ/pgfplots export (\include{} into a LaTeX document) -----------------------------
_PGF_MARKS = {"o": ("*", ""), "s": ("square*", ""), "^": ("triangle*", ""),
              "D": ("diamond*", ""), "v": ("triangle*", "rotate=180"), "P": ("oplus*", ""),
              "X": ("x", ""), "<": ("triangle*", "rotate=90"), ">": ("triangle*", "rotate=-90"),
              "*": ("star", ""), "h": ("pentagon*", "")}
_PGF_DASH = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dashdotted"}
TIKZ_FILE = "results_tikz.tex"
_PGF_LEGEND = ("legend columns=2, legend style={draw=none, /tikz/every even column/.style="
               "{column sep=8pt}}, legend cell align=left")
_PGF_GRID = "grid=major, grid style={line width=.2pt, draw=gray!25}"


def _tex_escape(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"),
                 ("_", "\\_")):
        s = s.replace(a, b)
    return s


def _letters(i):
    """xcolor names without digits: 0 -> 'a', 11 -> 'bb'."""
    return "".join(chr(ord("a") + int(c)) for c in str(i))


def _pgf_coords(xs, ys, positive=False):
    """coordinate list; non-finite points (and non-positive ones on a log axis) are left out."""
    return " ".join("(%.6g,%.6g)" % (x, y) for x, y in zip(xs, ys)
                    if np.isfinite(y) and (y > 0 or not positive))


def _pgf_plot(order, label_map, m, xs, ys, legend=False, positive=False, extra=""):
    i = order.index(m)
    mark, mopt = _PGF_MARKS[MARKERS[i]]
    s = ("      \\addplot[ndc%s, %s, mark=%s, mark options={solid%s}, thick, mark size=1.8pt%s] "
         "coordinates {%s};\n" % (_letters(i), _PGF_DASH[STYLES[i]], mark,
                                 "," + mopt if mopt else "", extra, _pgf_coords(xs, ys,
                                                                                positive)))
    return s + ("      \\addlegendentry{%s}\n" % _tex_escape(label_map[m]) if legend else "")


def _pgf_band(order, m, xs, lo, hi, positive=False):
    """translucent band between lo and hi (omitted if a bound is missing)."""
    if not all(np.isfinite(v) and (v > 0 or not positive) for v in list(lo) + list(hi)):
        return ""
    pts = _pgf_coords(xs, hi) + " " + _pgf_coords(xs[::-1], lo[::-1])
    return ("      \\addplot[draw=none, fill=ndc%s, fill opacity=0.12, forget plot] "
            "coordinates {%s} \\closedcycle;\n" % (_letters(order.index(m)), pts))


def _pgf_figure(body, legend_name, caption, label):
    return ("\n\\begin{figure}[tbp]\n  \\centering\n  \\begin{tikzpicture}\n" + body
            + "  \\end{tikzpicture}\n\n  \\medskip\n  \\ref{%s}\n  \\caption{%s}\n"
            "  \\label{%s}\n\\end{figure}\n" % (legend_name, caption, label))


def _pgf_grid_body(problems, panel, width_factor, hsep, ylabel, extra_opts=""):
    """groupplot with one panel per problem; panel(pr, first) returns the plot commands."""
    ncol = min(4, len(problems))
    nrow = int(np.ceil(len(problems) / ncol))
    out = ("    \\begin{groupplot}[group style={group size=%d by %d, horizontal sep=%s,\n"
           "        vertical sep=1.1cm, xlabels at=edge bottom, xticklabels at=edge bottom%s},\n"
           "      width=%.3f\\textwidth, height=3.4cm, xmode=log, %s,\n"
           "      tick label style={font=\\scriptsize}, label style={font=\\small},\n"
           "      title style={font=\\small, yshift=-2pt}, xlabel={distance $r$ to $x^*$},\n"
           "      ylabel={%s}, %s]\n" % (ncol, nrow, hsep, extra_opts[0] if extra_opts else "",
                                        width_factor / ncol, _PGF_GRID, ylabel, _PGF_LEGEND
                                        + ", legend to name=%s" % extra_opts[1]
                                        if extra_opts else _PGF_LEGEND))
    for n, pr in enumerate(problems):
        out += panel(pr, n == 0)
    return out + "    \\end{groupplot}\n"


def write_tikz(outdir, methods, problems, radii, table, agg, order, label_map):
    """Write the success-rate / cost figures as pgfplots code to outdir/TIKZ_FILE.

    The file is a fragment (colour definitions and figure environments) to be included with
    \\include{} or \\input{}. Preamble: \\usepackage{pgfplots}, \\pgfplotsset{compat=1.16},
    \\usepgfplotslibrary{groupplots}, \\usetikzlibrary{plotmarks}; run LaTeX twice (legends).
    The iteration figures are appended by common_iteration_plots.
    """
    out = ["% Generated by distance_benchmark.make_plots -- do not edit by hand.",
           "% Preamble requirements:",
           "%   \\usepackage{pgfplots}  \\pgfplotsset{compat=1.16}",
           "%   \\usepgfplotslibrary{groupplots}  \\usetikzlibrary{plotmarks}",
           "% Run LaTeX twice (the legends are referenced with \\ref).",
           "% Problems: " + ", ".join(problems)]
    for m in methods:
        i = order.index(m)
        out.append("\\definecolor{ndc%s}{HTML}{%s}" % (_letters(i), COLORS[i][1:].upper()))
    xl = "xlabel={distance $r$ to $x^*$}"

    # Figure 1: aggregate success rate and median cost
    body = ("    \\begin{groupplot}[group style={group size=2 by 1, horizontal sep=2.2cm},\n"
            "      width=0.46\\textwidth, height=5.2cm, xmode=log, %s,\n"
            "      tick label style={font=\\small}, label style={font=\\small}, %s]\n"
            % (_PGF_GRID, xl))
    body += ("    \\nextgroupplot[ylabel={success rate (all problems)}, ymin=-0.03, ymax=1.03,\n"
             "      %s, legend to name=ndLegendAggregate]\n" % _PGF_LEGEND)
    for m in methods:
        body += _pgf_plot(order, label_map, m, radii, [agg[(m, r)][0] for r in radii], True)
    body += "    \\nextgroupplot[ylabel={segment integrations (median)}, ymode=log]\n"
    for m in methods:
        body += _pgf_band(order, m, radii, [agg[(m, r)][2] for r in radii],
                          [agg[(m, r)][3] for r in radii], positive=True)
        body += _pgf_plot(order, label_map, m, radii, [agg[(m, r)][1] for r in radii],
                          positive=True)
    body += "    \\end{groupplot}\n"
    out.append(_pgf_figure(
        body, "ndLegendAggregate",
        "Success rate and median number of segment integrations (successful runs, IQR band) "
        "versus the distance $r$ of the start point to the reference solution.",
        "fig:newton-distance-aggregate"))

    # Figure 2: success rate per problem
    def panel(pr, first):
        s = "    \\nextgroupplot[title={%s}, ymin=-0.03, ymax=1.03]\n" % pr
        for m in methods:
            s += _pgf_plot(order, label_map, m, radii, [table[(m, pr, r)][0] for r in radii],
                           first)
        return s
    body = _pgf_grid_body(problems, panel, 0.93, "0.35cm", "success rate",
                          (", ylabels at=edge left, yticklabels at=edge left",
                           "ndLegendProblems"))
    out.append(_pgf_figure(
        body, "ndLegendProblems",
        "Success rate versus the distance $r$ of the start point to the reference solution, "
        "per problem.", "fig:newton-distance-problems"))
    path = os.path.join(outdir, TIKZ_FILE)
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    return path


def append_tikz_iterations(outdir, methods, problems, radii, order, label_map, its, common,
                           mean_ci):
    """Append the iteration figures (common start points) to the file of write_tikz."""
    n_r = {r: sum(1 for k in common if k[1] == r) for r in radii}
    all_its = [its[k][m] for k in common for m in methods]
    k_max = int(np.percentile(all_its, 99.5)) + 1 if all_its else 1
    k_min = min(all_its, default=0)

    # Figure 3: mean iterations (95% CI) and ECDF of the iterations, all problems
    ticks = ",".join("%g" % r for r in radii)
    ticklabels = ",".join("{\\shortstack{$%g$\\\\$n{=}%d$}}" % (r, n_r[r]) for r in radii)
    body = ("    \\begin{groupplot}[group style={group size=2 by 1, horizontal sep=2.2cm},\n"
            "      width=0.46\\textwidth, height=5.2cm, %s,\n"
            "      tick label style={font=\\small}, label style={font=\\small}]\n" % _PGF_GRID)
    body += ("    \\nextgroupplot[xmode=log, xtick={%s}, xticklabels={%s}, xminorticks=false,\n"
             "      xlabel={distance $r$ to $x^*$},\n"
             "      ylabel={iterations until convergence (mean, 95\\%% CI)},\n"
             "      %s, legend to name=ndLegendIterations]\n"
             % (ticks, ticklabels, _PGF_LEGEND))
    for m in methods:
        st = [mean_ci([its[k][m] for k in common if k[1] == r]) for r in radii]
        mu = np.array([s[0] for s in st])
        ci = np.array([s[1] for s in st])
        body += _pgf_band(order, m, radii, mu - ci, mu + ci)
        body += _pgf_plot(order, label_map, m, radii, mu, True)
    body += ("    \\nextgroupplot[xlabel={iterations $k$ (clipped at the 99.5th percentile)},\n"
             "      ylabel={fraction converged within $k$ iterations},\n"
             "      xmin=%g, xmax=%g, ymin=-0.03, ymax=1.03]\n" % (k_min - 0.5, k_max + 0.5))
    for m in methods:
        v = np.sort([its[k][m] for k in common])
        if v.size:
            ks = np.arange(max(0, k_min - 1), k_max + 2)
            frac = np.searchsorted(v, ks, side="right") / v.size
            i = order.index(m)
            body += ("      \\addplot[ndc%s, %s, thick, const plot] coordinates {%s};\n"
                     % (_letters(i), _PGF_DASH[STYLES[i]], _pgf_coords(ks, frac)))
    body += "    \\end{groupplot}\n"
    figs = _pgf_figure(
        body, "ndLegendIterations",
        "Iterations until convergence on the start points where all methods converged: "
        "mean with 95\\% confidence interval versus the distance $r$ (number $n$ of common "
        "start points below each radius) and empirical distribution over all problems.",
        "fig:newton-distance-iterations")

    # Figure 4: mean iterations per problem
    def panel(pr, first):
        n = sum(1 for k in common if k[0] == pr)
        s = "    \\nextgroupplot[title={%s ($n$ = %d)}]\n" % (pr, n)
        for m in methods:
            s += _pgf_plot(order, label_map, m, radii,
                           [mean_ci([its[k][m] for k in common if k[0] == pr and k[1] == r])[0]
                            for r in radii], first)
        return s
    body = _pgf_grid_body(problems, panel, 0.80, "1.2cm", "mean iterations",
                          ("", "ndLegendIterProblems"))
    figs += _pgf_figure(
        body, "ndLegendIterProblems",
        "Mean number of iterations on the common start points of each problem versus the "
        "distance $r$ of the start point to the reference solution.",
        "fig:newton-distance-iterations-problems")
    with open(os.path.join(outdir, TIKZ_FILE), "a") as fh:
        fh.write(figs)


def legend_columns(methods, label_map):
    """Four legend columns fit the 10 in wide figures only for labels up to ~34 characters."""
    return 4 if max(len(label_map[m]) for m in methods) <= 34 else 3


def common_iteration_plots(plt, rows, methods, problems, radii, style, label_map, outdir):
    """Iterations to convergence on the start points where every method converged.

    A start point is a (problem, radius, direction) triple; only triples whose runs converged
    for all methods in the CSV are used, so every method is compared on the same set.
    Returns the lines of the corresponding table for summary.txt.
    """
    its = {}  # (problem, radius, direction) -> {method: iterations}
    ok = {}
    for x in rows:
        key = (x["problem"], float(x["radius"]), int(x["direction"]))
        its.setdefault(key, {})[x["method"]] = int(x["iters"])
        ok[key] = ok.get(key, True) and x["status"] == "converged"
    common = sorted(k for k in its if ok[k] and all(m in its[k] for m in methods))
    ncol_leg = legend_columns(methods, label_map)
    same_root = {}
    for x in rows:
        key = (x["problem"], float(x["radius"]), int(x["direction"]))
        if key in set(common):
            same_root.setdefault(key, set()).add(x["root"])
    mixed = sum(1 for k in common if len(same_root.get(k, ())) > 1)

    def mean_ci(v):
        v = np.asarray(v, float)
        if v.size == 0:
            return np.nan, np.nan
        half = 1.96 * v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0
        return v.mean(), half

    # Figure A: mean iterations vs radius (95% CI) and ECDF of iterations, all problems
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    n_r = {r: sum(1 for k in common if k[1] == r) for r in radii}
    for m in methods:
        stats = [mean_ci([its[k][m] for k in common if k[1] == r]) for r in radii]
        mu = np.array([s[0] for s in stats])
        ci = np.array([s[1] for s in stats])
        ax1.plot(radii, mu, **style[m])
        ax1.fill_between(radii, mu - ci, mu + ci, color=style[m]["color"], alpha=0.12,
                         linewidth=0)
        v = np.sort([its[k][m] for k in common])
        if v.size:
            ks = np.arange(0, v.max() + 2)
            ax2.step(ks, np.searchsorted(v, ks, side="right") / v.size, where="post",
                     color=style[m]["color"], linestyle=style[m]["linestyle"], linewidth=2,
                     label=label_map[m])
    ax1.set(xscale="log", xlabel="distance $r$ to $x^*$",
            ylabel="iterations until convergence\n(mean, 95%s CI; common start points)"
            % ("\\%" if plt.rcParams["text.usetex"] else "%"))
    ax1.set_xticks(radii)
    ax1.set_xticklabels(["%g\n$n$=%d" % (r, n_r[r]) for r in radii], fontsize=8)
    ax1.minorticks_off()
    all_its = [its[k][m] for k in common for m in methods]
    k_max = int(np.percentile(all_its, 99.5)) + 1 if all_its else 1  # clip the long tail
    ax2.set(xlabel="iterations $k$ (axis clipped at the 99.5th percentile)",
            xlim=(min(all_its, default=0) - 0.5, k_max + 0.5), ylim=(-0.03, 1.03),
            ylabel="fraction of common start points\nconverged within $k$ iterations")
    ax2.xaxis.get_major_locator().set_params(integer=True)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol_leg, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "iterations_common." + ext), dpi=200)
    plt.close(fig)

    # Figure B: mean iterations vs radius per problem (common start points of that problem)
    ncol = min(4, len(problems))
    nrow = int(np.ceil(len(problems) / ncol))
    height = 2.5 * nrow + 0.9
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * max(ncol, 3), height), sharex=True,
                             squeeze=False)
    for ax, pr in zip(axes.flat, problems):
        for m in methods:
            ax.plot(radii, [mean_ci([its[k][m] for k in common
                                     if k[0] == pr and k[1] == r])[0] for r in radii],
                    **style[m])
        ax.set_xscale("log")
        ax.set_title("%s ($n$ = %d)" % (pr, sum(1 for k in common if k[0] == pr)), fontsize=10)
    for ax in axes.flat[len(problems):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean iterations")
    for i, ax in enumerate(axes.flat[:len(problems)]):
        if i + ncol >= len(problems):
            ax.set_xlabel("distance $r$ to $x^*$")
            ax.xaxis.set_tick_params(labelbottom=True)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol_leg, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / height))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "iterations_common_per_problem." + ext), dpi=200)
    plt.close(fig)

    append_tikz_iterations(outdir, methods, problems, radii, list(style), label_map, its,
                           common, mean_ci)
    w = max(32, max(len(label_map[m]) for m in methods))
    lines = ["", "Iterations on start points where all methods converged "
             "(%d of %d; %d of them with different roots across methods)"
             % (len(common), len(its), mixed),
             "%-*s %8s %6s %11s %9s" % (w, "method", "radius", "n", "mean its", "med. its")]
    for m in methods:
        for r in radii:
            v = [its[k][m] for k in common if k[1] == r]
            lines.append("%-*s %8.3g %6d %11.2f %9.0f" % (
                w, label_map[m], r, len(v), np.mean(v) if v else np.nan,
                np.median(v) if v else np.nan))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", type=int, nargs="+", default=list(range(19, 34)))
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--radii", type=float, nargs="+",
                    default=[0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
    ap.add_argument("--dirs", type=int, default=20, help="random directions per radius")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scaling", choices=["solution", "none"], default="none")
    ap.add_argument("--num-lifts", type=int, default=25,
                    help="shooting intervals N (qn_benchmark.py uses 25)")
    ap.add_argument("--tol", type=float, default=1e-8, help="residual tolerance")
    ap.add_argument("--max-iter", type=int, default=100, help="same limit for every method")
    ap.add_argument("--root-tol", type=float, default=1e-6,
                    help="scaled distance below which a converged run counts as x*")
    ap.add_argument("--integrator", choices=["rk", "cvodes"], default="rk",
                    help="'rk': fixed-step RK4 (20 steps per interval); 'cvodes': adaptive")
    ap.add_argument("--int-tol", type=float, default=1e-12,
                    help="abstol = reltol of the adaptive integrator")
    ap.add_argument("--ref-init", default=None,
                    help="reference_solutions.json of another run: seek the same roots")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--outdir", default=os.path.join("results", "distance"))
    ap.add_argument("--check", action="store_true", help="consistency checks against utils/")
    ap.add_argument("--plot", action="store_true", help="plots and summary from the CSV")
    args = ap.parse_args()

    if args.check:
        with np.errstate(all="ignore"):
            ok = run_checks(args)
        raise SystemExit(0 if ok else 1)
    if args.plot:
        make_plots(args)
        return
    run_benchmark(args)


if __name__ == "__main__":
    main()
