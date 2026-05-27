import casadi as cs
import numpy as np
import matplotlib.pyplot as plt
import utils.get_problem as get_p
import utils.create_bvp as create_bvp
import utils.initialization as initialization
import utils.newton as newton
import utils.quasi_newton as qn
import utils.lifting as lifting
import utils.qn_updates as qn_updates


# settings
step_control = False
init_type = "auto"  # initialization of intermediate variables ("auto" or "lin")
log_results = True  # write results into log file
plot_region = False     # plot the local contraction as a heatmap
plot_auto_lift = True  # plot the current lifting for every step of auto_lifted_newton
plot_results = True  # plot the convergence comparison for the different algorithms
plot_delay = 5  # 0.25          # how long to show each plot
verbose = True  # print out all Newton iterations


if (log_results):
    f = open("results.log", "w")
    header = "BVP | lambda | starting point | def. | Alg. 3 | rep. Alg. 3 | Alg. 5 + rep. Alg. 3"
    f.write(header + "\n")
    f.close()


for p in range(19, 45):
    curr_name = "T" + str(p)

    # get problem details
    problem = get_p.get_problem(p)

    ode = problem.get_ode()
    R = problem.get_boundary_fct()
    min_t, max_t, num_lifts = problem.get_grid_details()

    init = problem.get_init()
    print(init["s_start"])
    # init["s_start"] = cs.DM(start_values[p - 1])
    s_dim = init["s_dim"]

    # define time grid
    grid = {}
    time_points = [min_t + (max_t - min_t) * i / num_lifts for i in range(num_lifts + 1)]
    grid["time"] = time_points

    # Specify Quasi-Newton type
    qn_update = qn_updates.broyden_der
    inv_start_type = "def"
    # inv_start_type = "eye"

    # create unlifted version
    if (verbose):
        print("----" * 10)
        print("UNLIFTED:")

    grid["lift"] = [0 for i in range(len(time_points))]
    B_def = create_bvp.create_bvp(ode, R, grid, s_dim)
    if inv_start_type == "eye":
        DG_inv_start = cs.DM_eye(B_def.numel_in())
        DG_start = cs.DM_eye(B_def.numel_in())
    else:
        DG_inv_start = qn_updates.get_exact_inverse(B_def, init["s_start"])
        DG_start = qn_updates.get_exact_jac(B_def, init["s_start"])
    _, func_arr = qn.quasi_newton(
        B_def,
        DG_start,
        qn_update,
        init["s_start"],
        opts={"verbose": verbose, "step_control": step_control, "max_iter": 100})
    default_conv = [float(el) for el in func_arr]

    qn_update = qn_updates.exact_der
    # lift at every point to compute all possible steps
    if init_type == "auto":
        s_init = initialization.initialize(init, grid, ode)
    else:
        s_init = initialization.initialize_lin(init, grid)

    grid["lift"] = [1 for i in range(len(time_points))]
    B_lift_all = create_bvp.create_bvp(ode, R, grid, s_dim)
    if inv_start_type == "eye":
        DG_inv_start = cs.inv(qn_updates.get_eye_init(B_lift_all, s_init, s_dim))
    else:
        DG_inv_start = qn_updates.get_exact_inverse(B_lift_all, s_init)
    first_iter, _ = qn.quasi_newton_inv(
        B_lift_all,
        DG_inv_start,
        qn_update,
        s_init,
        opts={"verbose": False, "step_control": step_control, "max_iter": 1})

    # graph-based lifting
    if (verbose):
        print("----" * 10)
        print("GRAPH LIFTING:")

    # Specify Quasi-Newton type
    def block_broyden(DG, x, dx, y_old, y_new):
        global s_dim
        return qn_updates.blockwise_broyden(DG, x, dx, y_old, y_new, s_dim)

    qn_update = block_broyden

    graph_lift = lifting.best_graph_lift(ode, R, time_points, first_iter, time_points,
                                         s_dim, verbose=False)
    grid["lift"] = initialization.convert_lifting(graph_lift, time_points)
    # grid["lift"] = [1] * 11
    lift_init = initialization.select_states(s_init, s_dim, grid["lift"])
    B_graph_lift = create_bvp.create_bvp(ode, R, grid, s_dim)
    if inv_start_type == "eye":
        DG_start = qn_updates.get_eye_init(B_lift_all, lift_init, s_dim)
        DG_inv_start = cs.inv(DG_start)
    else:
        DG_inv_start = qn_updates.get_exact_inverse(B_graph_lift, lift_init)
        DG_start = qn_updates.get_exact_jac(B_graph_lift, lift_init)

    sol, func_arr = qn.quasi_newton(
        B_graph_lift,
        DG_start,
        qn_update,
        lift_init,
        opts={"verbose": verbose, "step_control": step_control})
    graph_conv = [float(el) for el in func_arr]

    # plot solution
    import utils.plot_states as ps

    plot_init = {"sol": sol,
                 "s_dim": s_dim
                 }
    fig = plt.figure(figsize=(12, 10))
    ps.plot_segmented(fig, plot_init, grid, ode)
    plt.pause(1)
    plt.close()

    #################
    # best lifting for every iteration
    #################
    if (verbose):
        print("----" * 10)
        print("AUTOMATIC LIFTING:")
    func_arr = qn.auto_lifted_broyden_all(
        problem, block_broyden, s_init=s_init,
        opts={
            "verbose": verbose,
            "plot": plot_auto_lift,
            "step_control": step_control
        })
    auto_conv = [float(el) for el in func_arr]

    ##############
    # Graph-based lifting without block structure
    ##############
    # Specify Quasi-Newton type

    if (verbose):
        print("----" * 10)
        print("DENSE LIFTING:")

    def plot_broyden(DG, x, dx, y_old, y_new):
        global s_dim
        '''
        plt.title("regular")
        plt.imshow(np.array(np.abs(DG) > 0, dtype=float), vmax=2, vmin=0, cmap="Greys")
        plt.colorbar()
        plt.pause(2.01)
        plt.clf()
        '''
        return qn_updates.broyden_der(DG, x, dx, y_old, y_new)

    qn_update = plot_broyden

    graph_lift = lifting.best_graph_lift(ode, R, time_points, first_iter, time_points,
                                         s_dim, verbose=False)
    grid["lift"] = initialization.convert_lifting(graph_lift, time_points)
    # grid["lift"] = [1] * 11
    lift_init = initialization.select_states(s_init, s_dim, grid["lift"])
    B_graph_lift = create_bvp.create_bvp(ode, R, grid, s_dim)
    if inv_start_type == "eye":
        DG_start = qn_updates.get_eye_init(B_graph_lift, lift_init, s_dim)
        DG_inv_start = cs.inv(DG_start)
    else:
        DG_inv_start = qn_updates.get_exact_inverse(B_graph_lift, lift_init)
        DG_start = qn_updates.get_exact_jac(B_graph_lift, lift_init)

    sol, func_arr = qn.quasi_newton(
        B_graph_lift,
        DG_start,
        qn_update,
        lift_init,
        opts={
            "verbose": verbose,
            "step_control": step_control
        })

    dense_conv = [float(el) for el in func_arr]

    if (log_results):
        f = open("results.log", "a")
        if (np.isnan(default_conv[-1])):
            def_iter = "-"
        else:
            def_iter = str(len(default_conv) - 1)
        # lifting with block updates
        if (np.isnan(graph_conv[-1])):
            fs_iter = "-"
        else:
            fs_iter = str(len(graph_conv) - 1)
        # lifting with dense updates
        if (np.isnan(dense_conv[-1])):
            dense_iter = "-"
        else:
            dense_iter = str(len(dense_conv) - 1)
        # adaptive "lifting"
        if (np.isnan(auto_conv[-1])):
            heur_auto_iter = "-"
        else:
            heur_auto_iter = str(len(auto_conv) - 1)

        start_log = str(init["s_start"])
        table_list = curr_name + " & " + str(problem.lamb) + " & $" + start_log + "$ & $"
        table_list += def_iter + "$ & $" + str(dense_iter) + "$ & $" + fs_iter
        table_list += "$ & $" + heur_auto_iter + "$ \\\\ \n"
        f.write(table_list)
        f.close()

    if (plot_results):
        plt.plot([i for i in range(len(default_conv))], default_conv, label="no lifting")
        plt.plot([i for i in range(len(graph_conv))], graph_conv, label="graph lifting block",
                 linestyle="-.")
        plt.plot([i for i in range(len(dense_conv))], dense_conv, label="graph lifting dense",
                 linestyle=":")
        plt.plot([i for i in range(len(auto_conv))], auto_conv, label="auto lifting",
                 linestyle="--")
        """
        plt.plot([i for i in range(len(heur_auto_conv))], heur_auto_conv, label="heuristic + auto",
                 linestyle="--")
        """
        plt.legend()
        plt.yscale("log")
        plt.title("BVP T" + str(p))
        plt.pause(plot_delay)
        plt.close()

