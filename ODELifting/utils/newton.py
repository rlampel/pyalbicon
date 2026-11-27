import casadi as cs
import numpy as np
import scipy.sparse
import matplotlib.pyplot as plt
from . import create_bvp, initialization, lifting, plot_states


def _as_sparse(A):
    """casadi DM (or array) -> scipy.sparse matrix. DM.sparse() is several times faster
    than DM.full() for the large, partly sparse lifted Jacobians."""
    if isinstance(A, cs.DM):
        return A.sparse()
    if scipy.sparse.issparse(A):
        return A
    return scipy.sparse.csc_matrix(np.asarray(A, dtype=float))


def _as_vector(b):
    return (b.full() if hasattr(b, "full") else np.asarray(b, dtype=float)).ravel()


def solve_dense(A, b):
    """Solve A x = b with a dense LAPACK LU (NumPy); returns a casadi DM column vector.

    cs.solve(DM, DM) defaults to sparse QR, which is orders of magnitude slower on the
    (nearly) dense integrator blocks of the lifted Jacobian. A singular matrix raises
    RuntimeError, like cs.solve does, so callers can handle both in the same way.
    """
    A = _as_sparse(A).toarray()
    b = _as_vector(b)
    try:
        return cs.DM(np.linalg.solve(A, b))
    except np.linalg.LinAlgError as e:
        raise RuntimeError(str(e))


def solve_condensed(A, b, x_dim):
    """Solve J dx = b for the Jacobian J of a lifted BVP from create_bvp.create_bvp by
    condensing; returns dx as a casadi DM column vector.

    With m lifted intermediate nodes the unknowns are dx = (dx_0, ..., dx_m) (blocks of
    size x_dim) and J has the block structure
        row k < m (matching):  A_k dx_k - dx_{k+1} = b_k
        row m (boundary):      C_0 dx_0 + C_m dx_m = b_m,
    so dx_k = M_k dx_0 + v_k with M_0 = I, v_0 = 0, M_{k+1} = A_k M_k,
    v_{k+1} = A_k v_k - b_k, and dx_0 solves the x_dim x x_dim system
        (C_0 + C_m M_m) dx_0 = b_m - C_m v_m.
    This costs m products of x_dim x x_dim matrices and one LU of size x_dim instead of
    a dense LU of size (m + 1) x_dim. A singular condensed matrix raises RuntimeError,
    like solve_dense.
    """
    J = _as_sparse(A).tocsr()
    b = _as_vector(b)
    d = x_dim
    m = J.shape[1] // d - 1
    if m == 0:  # single shooting: nothing to condense
        return solve_dense(J, b)

    def blk(i, j):  # only these blocks are converted to dense arrays
        return J[i * d:(i + 1) * d, j * d:(j + 1) * d].toarray()

    A_list = [blk(k, k) for k in range(m)]
    M, v = np.eye(d), np.zeros(d)
    for k in range(m):
        M = A_list[k] @ M
        v = A_list[k] @ v - b[k * d:(k + 1) * d]
    C_m = blk(m, m)
    try:
        dx = np.linalg.solve(blk(m, 0) + C_m @ M, b[m * d:] - C_m @ v)
    except np.linalg.LinAlgError as e:
        raise RuntimeError(str(e))
    out = [dx]
    for k in range(m):  # forward substitution for the lifted nodes
        dx = A_list[k] @ dx - b[k * d:(k + 1) * d]
        out.append(dx)
    return cs.DM(np.concatenate(out))


def linear_solve(A, b, condense_dim=None):
    """solve_condensed if condense_dim (the state dimension) is given, else solve_dense."""
    if condense_dim:
        return solve_condensed(A, b, condense_dim)
    return solve_dense(A, b)


def trust_region(G, x, dx, start_mu=1, TOL=1.e-6, verbose=False):
    """Deuflhard's residual-based trust region algorithm.

    Keyword arguments:
        G   -- casadi function
        x   -- starting point
        dx  -- current step
        start_mu   -- initial estimate for residual contraction parameter
        TOL -- final tolerance
        verbose -- print additional information
    """
    lam_min = 1.e-11
    mu = start_mu
    if (np.isnan(mu)):
        mu = np.inf
        lam = 1
    else:
        lam = np.min([1, mu])
    new_lam = 0
    flag = False

    while (True):
        if (verbose):
            print("trust region with lam = ", lam)
        if (np.abs(lam) < lam_min):
            print("Step size too small!")
            # flag = True
            break
        x_next = x + lam * dx
        # compute monitoring quantities
        theta = cs.norm_2(G(x_next)) / cs.norm_2(G(x))
        if (np.isnan(theta)):
            theta = np.inf

        mu = 0.5 * lam**2 * cs.norm_2(G(x)) / cs.norm_2(G(x_next) - (1 - lam) * G(x))
        mu = float(mu)
        if (np.isnan(mu)):
            mu = np.inf

        if (theta >= 1 - lam / 4):
            new_lam = np.min(np.array([mu, 0.5 * lam]).flatten())
            lam = new_lam
        else:
            break

    return lam, mu, flag


def newton(G, x_start, opts={}):
    """More accurate version of Newton's method that computes and inverts the Jacobian.

    Keyword arguments:
        G       -- casadi function for which Newton's method is performed
        x_start -- start point of Newton's method
        opts    -- dict that contains further option:
                    - TOL       -- final residual tolerance
                    - max_iter  -- maximum number of iterations
                    - verbose   -- print outputs or not
                    - condense_dim -- state dimension: solve the Newton systems by
                                   condensing (solve_condensed); G must then come from
                                   create_bvp.create_bvp. Default None: dense LU
                    - segment_jacobian -- if G comes from create_bvp.create_bvp, assemble
                                   the Jacobian from the stretch sensitivities
                                   (create_bvp.segment_jacobian, default True) instead
                                   of differentiating G as a whole
    """
    TOL = opts.get("TOL", 1.e-8)
    max_iter = opts.get("max_iter", 500)
    verbose = opts.get("verbose", False)
    condense_dim = opts.get("condense_dim")

    x = x_start
    dim_x = x_start.shape[0]
    counter = 0

    func_val = G(x)
    func_norm = cs.norm_2(func_val)
    func_arr = [func_norm]
    if opts.get("segment_jacobian", True):
        DG = create_bvp.jacobian_function(G)
    else:
        y = cs.MX.sym('y', dim_x)
        DG = cs.Function('J', [y], [cs.jacobian(G(y), y)], ['x_in'], ['J'])

    while (func_norm > TOL and counter < max_iter):
        dx = -linear_solve(DG(x), func_val, condense_dim)
        counter += 1
        # lam, _, _ = trust_region(G, x, dx)
        lam = 1
        x = x + lam * dx
        func_val = G(x)
        func_norm = cs.norm_2(func_val)
        func_arr += [func_norm]
        if (verbose):
            print("Iteration: ", counter, "\t", x)
            print("norm: ", func_norm)
    return x, func_arr


def auto_lifted_newton(problem, lift_init=None, s_init=None, opts={}):
    """Newton's method that adapts the lifting in every iteration.

    Keyword arguments:
        problem     -- instance of the problem class for a bvp
        lift_init   -- given initial lifting
        s_init      -- given initialization
        opts        -- dict that contains further option:
                    - TOL       -- final residual tolerance
                    - max_iter  -- maximum number of iterations
                    - verbose   -- print outputs or not
                    - plot_iter -- plot the states in every iteration
                    - plot_delay -- how long to show the plot in every iteration
                    - return_state -- also return the final iterate (all nodes except the end point)
                    - condensing -- solve the Newton systems by condensing (solve_condensed)
                                    instead of a dense LU (default False)
                    - segment_jacobian -- assemble the Jacobian from the stretch
                                    sensitivities (default True), see newton()
    """
    TOL = opts.get("TOL", 1.e-8)
    max_iter = opts.get("max_iter", 500)
    verbose = opts.get("verbose", False)
    return_state = opts.get("return_state", False)
    condensing = opts.get("condensing", False)
    plot_iter = opts.get("plot", True)
    plot_delay = opts.get("plot_delay", 1)

    if (plot_iter):
        fig = plt.figure(figsize=(10, 7))

    # get ode and boundary function
    ode = problem.get_ode()
    R = problem.get_boundary_fct()

    # get initial values and dimension
    init = problem.get_init()
    s_dim = init["s_dim"]

    # get time grid
    min_t, max_t, num_lifts = problem.get_grid_details()
    grid = {}
    time_points = [min_t + (max_t - min_t) * i / num_lifts for i in range(num_lifts + 1)]
    grid["time"] = time_points

    # compute all intermediate values
    if (lift_init is None):
        grid["lift"] = [0 for i in range(len(time_points))]
    else:
        grid["lift"] = lift_init

    if (s_init is None):
        init["sol"] = initialization.initialize(init, grid, ode)
    else:
        init["sol"] = s_init
        init["sol"] = initialization.initialize(init, grid, ode)

    # lift function at all possible points except the end point t_N: a lifting variable there
    # would only add the trivial equation x(t_N) - s_N = 0 (no integration follows it)
    N = len(time_points) - 1
    full_lift = [1] * N + [0]
    grid["lift"] = full_lift
    B_lift_all = create_bvp.create_bvp(ode, R, grid, s_dim)

    if opts.get("segment_jacobian", True):
        DB_lift_all = create_bvp.jacobian_function(B_lift_all)
    else:
        S = cs.MX.sym("S", s_dim * N)
        DB_lift_all = cs.Function('DB', [S], [cs.jacobian(B_lift_all(S), S)])

    s_curr = init["sol"][:s_dim * N]  # FSInit gives all N + 1 nodes, drop the end point
    func_val = B_lift_all(s_curr)
    func_norm = cs.norm_2(func_val)
    func_arr = [func_norm]
    counter = 0

    while (func_norm > TOL and counter < max_iter):
        # perform Newton step with all lifting points
        ds = - linear_solve(DB_lift_all(s_curr), func_val, s_dim if condensing else None)
        # lam, _, _ = trust_region(B_lift_all, s_curr, ds)
        lam = 1
        s_next = s_curr + ds * lam
        counter += 1

        # determine best lifting
        graph_points = lifting.best_graph_lift(ode, R, time_points[:-1], s_next, time_points,
                                               s_dim, parallel=False)
        graph_lift = initialization.convert_lifting(graph_points, time_points)
        s_next = initialization.select_states(s_next, s_dim, graph_lift)

        # initialize other points automatically
        grid["lift"] = graph_lift
        init["sol"] = s_next
        s_curr = initialization.initialize(init, grid, ode)[:s_dim * N]

        func_val = B_lift_all(s_curr)
        func_norm = cs.norm_2(func_val)
        func_arr += [func_norm]
        if (plot_iter):
            plt.clf()
            plot_states.plot_segmented(fig, init, grid, ode)

            plt.title("Iteration " + str(counter), fontsize=22)
            plt.pause(plot_delay)

        if (verbose):
            print("Iteration: ", counter, "\t current best lift: ", graph_points)
            print("current values: ", s_curr)
            print(" current norm: ", func_norm)

    if (plot_iter):
        plt.pause(plot_delay)
        plt.close(fig)

    if (return_state):
        return func_arr, s_curr
    return func_arr

