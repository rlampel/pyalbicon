"""Distance-based benchmark for lifted exact Newton methods on the ODE BVPs T19-T33.

Same protocol as distance_benchmark.py (reference solution x*, start points
x0 = x* + r * D * u_j with fixed random unit directions, success rate and cost vs r), but
every method uses the exact Newton step with a fresh AD Jacobian in every iteration.

Methods (one ingredient changes at a time):
    ss          single shooting: unlifted Newton from x0
    ms          full multiple shooting (lifted at every node), FSInit
    ms_custom   full multiple shooting, custom initialization
    dp          full multiple shooting with DP-based FSInit in every iteration (Algorithm 4
                with exact Jacobians, = utils.newton.auto_lifted_newton): exact Newton step on
                the full lifting, then Algorithm 1 with the step values as candidates; nodes
                outside the chosen lifting are replaced via FSInit, the Jacobian always stays
                lifted at every node; FSInit at the start. By the chain rule this is the same
                iteration as Newton on the DP-chosen lifting G_I ("DP lifting").
    dp_custom   as dp, custom initialization
    dp_grow     as dp, but the lifting only grows: every DP call keeps all nodes of the
                current lifting lifted (their values are the Newton step values) and may only
                add lifting points (distance_benchmark.dp_keep); once all nodes are lifted this
                is plain multiple shooting. FSInit start (lifting {0})
    dp_grow_custom  as dp_grow, custom initialization; the lifting chosen by the DP of the
                custom initialization is the first lifting that is kept

    dp_fixed    FSInit start, one exact Newton step on the full lifting, DP on its step values
                (as in the first iteration of dp) chooses a lifting I; then exact Newton on G_I
                with I fixed, no further DP calls

Custom initialization: candidates x0 at every node, lifting and states chosen by
Algorithm 1 (distance_benchmark.BVPSetup.custom_init).

Cost model as in distance_benchmark.py: seg_evals counts integrations over one shooting
interval (G: N segments, one DP call: N(N+1)/2 segments), jac_evals counts exact Jacobians
(one per iteration; for every lifting it requires the sensitivities of all N segments).

Usage:
    python newton_distance_benchmark.py --check                     # consistency checks
    python newton_distance_benchmark.py --problems 19 20 --dirs 4   # small run
    python newton_distance_benchmark.py                             # full run (T19-T33)
    python newton_distance_benchmark.py --plot                      # figures + summary
Runs are appended to the CSV file and completed runs are skipped on restart.
"""
import argparse
import os

import casadi as cs
import numpy as np

import distance_benchmark as dist
import utils.get_problem as get_problem
import utils.newton as newton

# new methods are appended: a method's plot color is its index in METHODS
METHODS = ["ss", "ms", "ms_custom", "dp", "dp_custom", "dp_grow", "dp_grow_custom", "dp_fixed"]
LABELS = {"ss": "single shooting", "ms": "multiple shooting",
          "ms_custom": "multiple shooting + custom init.", "dp": "multiple shooting + DP-FSInit",
          "dp_custom": "multiple shooting + DP-FSInit + custom init.",
          "dp_grow": "growing DP lifting",
          "dp_grow_custom": "growing DP lifting + custom init.",
          "dp_fixed": "fixed DP lifting (first iteration)"}
# linear solver of the Newton step; --check swaps in cs.solve (as used in utils/newton.py),
# because on numerically singular Jacobians the two solvers round differently
SOLVE = np.linalg.solve


def newton_iterate(B, s, y, lift, post, tol, max_iter):
    """Exact Newton iteration on G_lift; post maps s + ds to (s_new, G(s_new))."""
    it = 0
    while np.all(np.isfinite(y)) and np.linalg.norm(y) > tol and it < max_iter:
        ds = -SOLVE(B.jac(s, lift), y)
        s, y = post(s + ds)
        it += 1
    return s, y, it


def run_newton(B, method, x0, tol, max_iter):
    if method == "ss":
        lift = B.unlifted
        return newton_iterate(B, x0, B.G(x0, lift), lift, lambda z: (z, B.G(z, lift)), tol,
                              max_iter)
    if method not in METHODS:
        raise ValueError(method)
    if method == "dp_fixed":
        s = B.fsinit(x0)
        y = B.G(s, B.full)
        if not np.all(np.isfinite(y)) or np.linalg.norm(y) <= tol or max_iter < 1:
            return s, y, 0
        # iteration 1: exact Newton step on the full lifting; its values are the DP candidates
        lift0, s_full, g_full, _ = B.dp(s - SOLVE(B.jac(s, B.full), y))
        # restrict state and residual to the chosen lifting (no extra integrations)
        s = dist.select(s_full, lift0, B.d)
        keep = [k for k in range(B.nc - 1) if lift0[k + 1]] + [B.nc - 1]
        y = np.reshape(g_full, (-1, B.d))[keep].ravel()
        s, y, it = newton_iterate(B, s, y, lift0, lambda z: (z, B.G(z, lift0)), tol,
                                  max_iter - 1)
        return s, y, it + 1
    if method.startswith("dp_grow"):
        if method.endswith("custom"):
            lift0, s, y, _ = B.dp(np.tile(x0, B.nc))  # = B.custom_init, plus the lifting
        else:
            lift0, s = B.unlifted, B.fsinit(x0)
            y = B.G(s, B.full)
        return newton_iterate(B, s, y, B.full, dist.growing_post(B, lift0), tol, max_iter)
    if method.endswith("custom"):
        s, y = B.custom_init(x0)
    else:
        s = B.fsinit(x0)
        y = B.G(s, B.full)
    if method.startswith("dp"):
        post = lambda z: B.dp(z)[1:3]
    else:
        post = lambda z: (z, B.G(z, B.full))
    return newton_iterate(B, s, y, B.full, post, tol, max_iter)


# --- consistency checks against utils/ (tier 1) -----------------------------------------
def run_checks(args):
    global SOLVE
    SOLVE = lambda A, b: np.array(newton.solve_dense(A, b)).ravel()
    rng = np.random.default_rng(0)
    ok = True
    k_cmp = 4

    def rel_err(a, b):
        """Error of residual histories relative to the largest residual so far: rounding in G
        scales with the size of the states, which a huge early residual reveals (T29)."""
        a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
        m = min(a.size, b.size)
        a, b = a[:m], b[:m]
        fa, fb = np.isfinite(a), np.isfinite(b)
        if np.any(fa != fb):
            return np.inf
        if not np.any(fa):
            return 0.0
        scale = np.maximum.accumulate(np.where(fb, np.abs(b), 0.0))
        return float(np.max(np.abs(a[fa] - b[fa]) / np.maximum(1.0, scale[fa])))

    def report(name, err, tol):
        nonlocal ok
        passed = err <= tol
        ok &= passed
        print("  %-52s %.2e  %s" % (name, err, "PASS" if passed else "FAIL"))

    def compare(name, method, x0, reference, tol):
        """Compare residual histories; a reference that raises (cvodes failure) must
        coincide with a non-finite residual in our history."""
        hist = history(B, method, x0)
        try:
            ref = [float(v) for v in reference()]
        except RuntimeError:
            report(name + " (utils raised)", 0.0 if not np.all(np.isfinite(hist))
                   else np.inf, 0.0)
            return
        report(name, rel_err(hist, ref), tol)

    def history(B, method, x0):
        """Residual norms of the first k_cmp iterations of run_newton."""
        hist = []
        B_G, B_dp = B.G, B.dp

        def rec_G(s, lift):
            g = B_G(s, lift)
            hist.append(np.linalg.norm(g))
            return g

        def rec_dp(z):
            out = B_dp(z)
            hist.append(np.linalg.norm(out[2]))
            return out
        B.G, B.dp = rec_G, rec_dp
        try:
            run_newton(B, method, x0, 0.0, k_cmp)
        except np.linalg.LinAlgError:
            pass
        finally:
            B.G, B.dp = B_G, B_dp
        return hist

    for p in args.problems:
        prob = get_problem.get_problem(p)
        n_prob = prob.get_grid_details()[2]
        B = dist.BVPSetup(p, args.num_lifts, args.integrator, args.int_tol,
                          **dist.setup_kwargs(args))
        x_def = B.s_start
        u = rng.normal(size=x_def.size)
        starts = [("default start", x_def),
                  ("perturbed start", x_def + 0.1 * np.maximum(np.abs(x_def), 1.0)
                   * u / np.linalg.norm(u))]
        for label, x0 in starts:
            print("T%d (N = %d), %s" % (p, B.N, label))
            with np.errstate(all="ignore"):
                # (a) single shooting vs utils.newton.newton on the unlifted residual
                G_ss = B.bvp(B.unlifted)
                compare("single shooting vs newton.newton", "ss", x0, lambda: newton.newton(
                    G_ss, cs.DM(x0), {"TOL": 0.0, "max_iter": k_cmp})[1], 1e-8)
                # (b) multiple shooting vs utils.newton.newton on the full lifting
                G_ms = B.bvp(B.full)
                compare("multiple shooting vs newton.newton", "ms", x0, lambda: newton.newton(
                    G_ms, cs.DM(B.fsinit(x0)), {"TOL": 0.0, "max_iter": k_cmp})[1], 1e-8)
                # (c) DP lifting vs utils.newton.auto_lifted_newton (uses the problem grid)
                if args.integrator != "rk":
                    print("  DP check skipped (auto_lifted_newton integrates with rk)")
                elif B.N == n_prob:
                    ref = newton.auto_lifted_newton(
                        prob, s_init=cs.DM(B.fsinit(x0)),
                        opts={"TOL": 0.0, "max_iter": k_cmp, "plot": False})
                    report("DP lifting vs auto_lifted_newton",
                           rel_err(history(B, "dp", x0), [float(v) for v in ref]), 1e-6)
                else:
                    print("  DP check skipped (problem grid has N = %d)" % n_prob)
                # (d) custom init: DP cost is not larger than FSInit / full candidates cost
                s_c, g_c = B.custom_init(x0)
                g_fs = B.G(B.fsinit(x0), B.full)
                report("custom init residual <= FSInit residual",
                       0.0 if dist._sq(g_c) <= dist._sq(g_fs) * (1 + 1e-12) else np.inf, 0.0)
                report("custom init residual assembly vs G",
                       rel_err(g_c, B.G(s_c, B.full)), 1e-10)
                # (e) AD Jacobian (integrator sensitivities) vs central differences of G
                s_fs = B.fsinit(x0)
                if not np.all(np.abs(s_fs) <= 1e6):  # O(h^2) error dominates (T23: |s|~1e121)
                    print("  Jacobian check skipped: FSInit states not finite or > 1e6")
                else:
                    J = B.jac(s_fs, B.full)
                    # adaptive steps make G noisy at the level int_tol / h: larger h for cvodes
                    h = (1e-6 if args.integrator == "rk" else 1e-4) * np.maximum(np.abs(s_fs),
                                                                                 1.0)
                    J_fd = np.column_stack([(B.G(s_fs + h[i] * e, B.full)
                                             - B.G(s_fs - h[i] * e, B.full)) / (2 * h[i])
                                            for i, e in enumerate(np.eye(s_fs.size))])
                    if np.all(np.isfinite(J_fd)):
                        report("Jacobian vs central differences",
                               float(np.max(np.abs(J - J_fd)) / max(1.0, np.max(np.abs(J)))),
                               1e-5)
    print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
    return ok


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
    ap.add_argument("--num-lifts", type=int, default=10, help="shooting intervals N")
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
    ap.add_argument("--end-lift", action="store_true",
                    help="old setup: the end point t_N is a lifting candidate (default: never "
                         "lifted, as in benchmark.py)")
    ap.add_argument("--dense-jacobian", dest="segment_jacobian", action="store_false",
                    help="old setup: cs.jacobian of G as a whole instead of the segment-wise "
                         "Jacobian (same matrix, only the timings differ)")
    ap.add_argument("--outdir", default=os.path.join("results", "newton_distance_noendlift"))
    ap.add_argument("--check", action="store_true", help="consistency checks against utils/")
    ap.add_argument("--plot", action="store_true", help="plots and summary from the CSV")
    args = ap.parse_args()

    if args.check:
        ok = run_checks(args)
        raise SystemExit(0 if ok else 1)
    if args.plot:
        dist.make_plots(args, METHODS, LABELS)
        return
    dist.run_benchmark(args, runner=run_newton)


if __name__ == "__main__":
    main()
