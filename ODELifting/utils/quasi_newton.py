import casadi as cs
import matplotlib.pyplot as plt
from . import initialization, create_bvp, condensing, newton, lifting, plot_states
from .newton import trust_region


def quasi_newton(G, DG, qn_update, x_start, opts={}):
    """General Quasi-Newton method.

    Keyword arguments:
        G       -- casadi function for which Newton's method is performed
        DG_inv  -- initial estimate for the inverse Jacobian
        qn_update -- Quasi-Newton function
        x_start -- start point of Newton's method
        opts    -- dict that contains further option:
                    - TOL       -- final residual tolerance
                    - max_iter  -- maximum number of iterations
                    - step_control -- use trust region or not
                    - verbose   -- print outputs or not
    """
    TOL = opts.get("TOL", 1.e-12)
    max_iter = opts.get("max_iter", 100)
    verbose = opts.get("verbose", False)
    step_control = opts.get("step_control", False)
    condense_jac = opts.get("condense_jac", False)
    condense_dim = opts.get("condense_dim", 2)

    #################
    # plot the difference between the exact Jacobian and the approximation
    X = cs.MX.sym('X', x_start.shape[0])
    DG_ex = cs.Function('DG_ex', [X], [cs.jacobian(G(X), X)])
    kappa_arr = []
    #################

    x = x_start
    counter = 0
    lam, mu = 1, 1
    y_old = G(x)
    func_norm = cs.norm_2(y_old)
    func_arr = [func_norm]
    while (func_norm > TOL and counter < max_iter):
        #  dx = -cs.solve(DG_start, G(x))
        if condense_jac:
            dx = condensing.condensed_step(DG, y_old, condense_dim)
        else:
            dx = - newton.solve_dense(DG, y_old)

        if step_control:
            flag = False
            lam, mu, flag = trust_region(G, x, dx, mu)
            if (flag):
                return cs.DM_nan(x.shape), func_arr + [cs.inf]
        counter += 1
        x = x + lam * dx
        y_new = G(x)
        func_norm = cs.norm_2(y_new)
        func_arr += [func_norm]
        if (verbose):
            print("Iteration: ", counter, "\t", x)
            print("norm: ", func_norm)
        # update Jacobian
        DG = qn_update(DG, x, lam * dx, y_old, y_new)
        y_old = y_new

        #################
        # compute Kappa
        kappa_curr = cs.norm_2(y_new - DG_ex(x) @ cs.inv(DG) @ y_new)
        kappa_curr /= cs.norm_2(y_new)
        kappa_arr += [kappa_curr]
        #################
    return x, kappa_arr  # func_arr


def quasi_newton_inv(G, DG_inv, qn_update, x_start, opts={}):
    """General Quasi-Newton method with approximated inverse Jacobian.

    Keyword arguments:
        G       -- casadi function for which Newton's method is performed
        DG_inv  -- initial estimate for the inverse Jacobian
        qn_update -- QuasiNewton function
        x_start -- start point of Newton's method
        opts    -- dict that contains further option:
                    - TOL       -- final residual tolerance
                    - max_iter  -- maximum number of iterations
                    - step_control -- use trust region or not
                    - verbose   -- print outputs or not
    """
    TOL = opts.get("TOL", 1.e-12)
    max_iter = opts.get("max_iter", 600)
    verbose = opts.get("verbose", False)
    step_control = opts.get("step_control", False)

    x = x_start
    counter = 0
    lam, mu = 1, 1
    y_old = G(x)
    func_norm = cs.norm_2(y_old)
    func_arr = [func_norm]
    while (func_norm > TOL and counter < max_iter):
        #  dx = -cs.solve(DG_start, G(x))
        dx = - DG_inv @ y_old
        if step_control:
            flag = False
            lam, mu, flag = trust_region(G, x, dx, mu)
            if (flag):
                return cs.DM_nan(x.shape), func_arr + [cs.inf]
        counter += 1
        x = x + lam * dx
        y_new = G(x)
        func_norm = cs.norm_2(y_new)
        func_arr += [func_norm]
        if (verbose):
            print("Iteration: ", counter, "\t", x)
            print("norm: ", func_norm)
        # update Jacobian
        DG_inv = qn_update(G, DG_inv, x, lam * dx, y_old, y_new)
        y_old = y_new
    return x, func_arr


# automatic lifting with Broyden's method when all blocks are preserved
def auto_lifted_broyden_all(problem, qn_update, DG_init=None, lift_init=None, s_init=None, opts={}):
    """Newton's method that adapt the lifting in every iteration.

    Keyword arguments:
        problem     -- instance of the problem class for a bvp
        lift_init   -- given initial lifting
        s_init      -- given initialization
        opts        -- dict that contains further option:
                    - TOL       -- final residual tolerance
                    - max_iter  -- maximum number of iterations
                    - verbose   -- print outputs or not
                    - condense_jac -- compute step with condensed Jacobian
                    - num_lifts -- specifiy number of lifting points manually
    """
    TOL = opts.get("TOL", 1.e-12)
    max_iter = opts.get("max_iter", 500)
    verbose = opts.get("verbose", False)
    plot_iter = opts.get("plot", True)
    plot_delay = opts.get("plot_delay", 0.1)
    step_control = opts.get("step_control", False)
    condense_jac = opts.get("condense_jac", False)
    num_lifts = opts.get("num_lifts", None)

    if (plot_iter):
        fig = plt.figure(figsize=(10, 7))

    # get ode and boundary function
    ode = problem.get_ode()
    R = problem.get_boundary_fct()

    # get initial values and dimension
    init = problem.get_init()
    s_dim = init["s_dim"]

    # get time grid
    min_t, max_t, def_num_lifts = problem.get_grid_details()

    if num_lifts is None:
        num_lifts = def_num_lifts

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

    # lift function at all possible points
    s_curr = init["sol"]
    grid["lift"] = [1 for i in range(len(time_points))]
    B_lift_all = create_bvp.create_bvp(ode, R, grid, s_dim)

    S = cs.MX.sym("S", s_dim * len(time_points))
    DB_lift_ex = cs.Function('DB', [S], [cs.jacobian(B_lift_all(S), S)])
    kappa_arr = []

    if (DG_init is None):
        DB_lift_all = DB_lift_ex(s_curr)
    else:
        DB_lift_all = DG_init

    y_old = B_lift_all(init["sol"])
    s_old = s_curr
    func_norm = cs.norm_2(y_old)
    func_arr = [func_norm]
    counter = 0
    lamb, mu = 1, 1
    while (func_norm > TOL and counter < max_iter):
        # perform Quasi-Newton step with all lifting points
        if condense_jac:
            ds = condensing.condensed_step(DB_lift_all, B_lift_all(s_curr), s_dim)
        else:
            ds = - newton.solve_dense(DB_lift_all, B_lift_all(s_curr))

        if step_control:
            lam, mu, flag = newton.trust_region(B_lift_all, s_curr, ds, mu)
        s_next = s_curr + lamb * ds
        counter += 1

        # determine best lifting
        graph_points = lifting.best_graph_lift(ode, R, time_points, s_next, time_points, s_dim)
        graph_lift = initialization.convert_lifting(graph_points, time_points)
        s_next = initialization.select_states(s_next, s_dim, graph_lift)

        # initialize other points automatically
        grid["lift"] = graph_lift
        init["sol"] = s_next
        s_curr = initialization.initialize(init, grid, ode)

        y_new = B_lift_all(s_curr)
        func_norm = cs.norm_2(y_new)
        func_arr += [func_norm]

        # update Jacobian
        DB_lift_all = qn_update(DB_lift_all, s_old, s_curr - s_old, y_old, y_new)
        y_old = y_new
        s_old = s_curr

        #################
        # compute Kappa
        kappa_curr = cs.norm_2(y_new - DB_lift_ex(s_curr) @ cs.inv(DB_lift_all) @ y_new)
        kappa_curr /= cs.norm_2(y_new)
        kappa_arr += [kappa_curr]
        #################

        if (plot_iter):
            plt.clf()
            plot_states.plot_segmented(fig, init, grid, ode)

            plt.title("Iteration " + str(counter), fontsize=22)
            plt.pause(plot_delay)

        if (verbose):
            print("Iteration: ", counter, "\t current best lift: ", graph_points)

    if (plot_iter):
        plt.pause(plot_delay)
        plt.close(fig)

    return func_arr

