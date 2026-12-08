import matplotlib.pyplot as plt
import utils.get_problem as get_p
import utils.create_bvp as create_bvp
import utils.initialization as initialization
import utils.newton as newton
import utils.lifting as lifting
import utils.heatmap as heatmap
import utils.heatmap_iter as heatmap_iter
import timeit
import os


# settings
log_results = False  # write results into log file
plot_contr_region = True  # plot the local contraction as a heatmap
plot_iter_region = True  # plot the number of required iterations as a heatmap
plot_auto_lift = False  # plot the current lifting for every step of auto_lifted_newton
plot_results = False  # plot the convergence comparison for the different algorithms
plot_delay = 0.5          # how long to show each newton iteration for repeated lifting
result_delay = 3        # how long to show the convergence plots
verbose = False        # print out all Newton iterations

# file where the results will be saved
dirname = os.path.dirname(__file__)
filename = os.path.join(dirname, "results/benchmark.log")
if (log_results):
    os.makedirs(os.path.dirname(filename), exist_ok=True)

if (log_results):
    f = open(filename, "w")
    header = "BVP | lambda | starting point | def. | full MS | Alg. 3 | rep. Alg. 3 | Alg. 5 + rep. Alg. 3"
    f.write(header + "\n")
    f.close()

# heatmaps: Lifting 0 (single shooting), Lifting 1 (Alg. 3), Lifting 3 (Alg. 5 + rep. Alg. 3),
# Lifting 4 (full multiple shooting, FSInit)
HEATMAP_TITLES = [r"\textbf{Lifting 0}", r"\textbf{Lifting 1}", r"\textbf{Lifting 3}",
                  r"\textbf{Lifting 4}"]
TITLE_SIZE, LABEL_SIZE, TICK_SIZE = 24, 20, 18


def plot_heatmap_row(maps, titles, xlb, xub, plot_dim, lb, ub, cmap, cbar_ticks, cbar_ticklabels,
                     cbar_label):
    """Plot heatmaps side by side in one row with a shared (narrow) colorbar on the right."""
    ticks = [0, (plot_dim - 1) / 2, plot_dim - 1]
    fig, axes = plt.subplots(1, len(maps), figsize=(5 * len(maps), 6), dpi=100, sharey=True)
    for k, (ax, m) in enumerate(zip(axes, maps)):
        im = ax.imshow(m, vmin=lb, vmax=ub, cmap=cmap)
        if titles is not None:
            ax.set_title(titles[k], size=TITLE_SIZE, y=1.05)
        ax.set_xlabel(r"initial $x_0$", size=LABEL_SIZE)
        ax.set_xticks(ticks)
        ax.set_xticklabels([xlb, (xlb + xub) / 2, xub], fontsize=TICK_SIZE)
        if k == 0:
            ax.set_ylabel(r"initial $x_1$", size=LABEL_SIZE)
            ax.set_yticks(ticks)
            ax.set_yticklabels([xub, (xlb + xub) / 2, xlb], fontsize=TICK_SIZE)
            im_first = im

    # add colorbar
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([axes[-1].get_position().x1 + 0.015,
                            axes[-1].get_position().y0,
                            0.015,
                            axes[-1].get_position().height])
    colorbar = fig.colorbar(im_first, cax=cbar_ax)
    colorbar.set_ticks(cbar_ticks)
    colorbar.set_label(label=cbar_label, fontsize=LABEL_SIZE)
    colorbar.set_ticklabels(cbar_ticklabels, fontsize=TICK_SIZE)
    plt.show()


for p in range(19, 34):
    curr_name = "T" + str(p)

    # get problem details
    problem = get_p.get_problem(p)
    ode = problem.get_ode()
    R = problem.get_boundary_fct()
    min_t, max_t, num_lifts = problem.get_grid_details()

    init = problem.get_init()
    s_dim = init["s_dim"]

    # define time grid
    grid = {}
    time_points = [min_t + (max_t - min_t) * i / num_lifts for i in range(num_lifts + 1)]
    grid["time"] = time_points
    

    # -------------------------------------------------------------------------------
    # plot local contraction as a heatmap
    if (plot_contr_region and s_dim == 2):
        plot_dim = 101       # resolution of the heatmap
        xlb, xub = -5, 5     # boundaries of the heatmap
        lb, ub = 0, 2        # limit contraction to values in [0,2]

        maps = [heatmap.plot_heatmap_default(ode, R, xlb, xub, plot_dim),
                heatmap.plot_heatmap_graph(ode, R, xlb, xub, plot_dim),
                heatmap.plot_heatmap_auto_const(problem, xlb, xub, plot_dim),
                heatmap.plot_heatmap_ms(ode, R, xlb, xub, plot_dim)]
        plot_heatmap_row(maps, HEATMAP_TITLES, xlb, xub, plot_dim, lb, ub, None,
                         [0, 0.5, 1, 1.5, 2], [0, 0.5, 1, 1.5, r"$\geq$2"],
                         r"contraction $\hat{h}_0$")
    # -------------------------------------------------------------------------------
    # plot the number of required iterations as a heatmap
    if (plot_iter_region and s_dim == 2):
        plot_dim = 101       # resolution of the heatmap
        xlb, xub = -5, 5     # boundaries of the heatmap
        lb, ub = 0, 20        # limit number of iterations to values in [0,20]

        maps = [heatmap_iter.plot_heatmap_default(ode, R, xlb, xub, plot_dim),
                heatmap_iter.plot_heatmap_graph(ode, R, xlb, xub, plot_dim),
                heatmap_iter.plot_heatmap_auto_const(problem, xlb, xub, plot_dim),
                heatmap_iter.plot_heatmap_ms(ode, R, xlb, xub, plot_dim)]
        plot_heatmap_row(maps, None, xlb, xub, plot_dim, lb, ub, "Grays",
                         [0, 5, 10, 15, 20], [0, 5, 10, 15, r"$\geq$20"],
                         r"number of iterations")
    # -------------------------------------------------------------------------------
    # create unlifted version
    if (verbose):
        print("----" * 10)
        print("UNLIFTED:")

    grid["lift"] = [0 for i in range(len(time_points))]

    start_time = timeit.default_timer()
    B_def = create_bvp.create_bvp(ode, R, grid, s_dim)
    _, func_arr = newton.newton(B_def, init["s_start"],
                                opts={"verbose": verbose})

    def_time = timeit.default_timer() - start_time
    default_conv = [float(el) for el in func_arr]

    # -------------------------------------------------------------------------------
    # full multiple shooting: lifted at every node except the end point t_N (R is affine in
    # x(t_N), see below), all variables initialized via FSInit from the start point
    if (verbose):
        print("----" * 10)
        print("FULL MULTIPLE SHOOTING:")

    start_time = timeit.default_timer()
    N = len(time_points) - 1
    grid["lift"] = [0 for i in range(len(time_points))]
    s_ms_init = initialization.initialize(init, grid, ode)[:s_dim * N]
    grid["lift"] = [1] * N + [0]
    B_ms = create_bvp.create_bvp(ode, R, grid, s_dim)
    _, func_arr = newton.newton(B_ms, s_ms_init, opts={"verbose": verbose})
    ms_time = timeit.default_timer() - start_time
    ms_conv = [float(el) for el in func_arr]
    grid["lift"] = [0 for i in range(len(time_points))]  # restore for the methods below

    # -------------------------------------------------------------------------------
    # graph-based lifting
    if (verbose):
        print("----" * 10)
        print("GRAPH LIFTING:")

    start_time = timeit.default_timer()
    # lift at every point except the end point t_N to compute all possible steps: R is affine
    # in x(t_N) for all problems, so a lifting variable at t_N would not change the Newton
    # iterates, it would only add a candidate to the graph of best_graph_lift
    N = len(time_points) - 1
    s_init = initialization.initialize(init, grid, ode)[:s_dim * N]
    grid["lift"] = [1] * N + [0]

    # determine best lifting and perform first step
    B_lift_all = create_bvp.create_bvp(ode, R, grid, s_dim)
    first_iter, first_norm = newton.newton(B_lift_all, s_init,
                                           opts={"verbose": False, "max_iter": 1})

    graph_lift = lifting.best_graph_lift(ode, R, time_points[:-1], first_iter, time_points,
                                         s_dim, verbose=False, parallel=False)
    grid["lift"] = initialization.convert_lifting(graph_lift, time_points)
    lift_init = initialization.select_states(first_iter, s_dim, grid["lift"])

    B_graph_lift = create_bvp.create_bvp(ode, R, grid, s_dim)
    _, func_arr = newton.newton(B_graph_lift, lift_init,
                                opts={"verbose": verbose})
    func_arr = [first_norm[0]] + func_arr
    graph_time = timeit.default_timer() - start_time

    graph_conv = [float(el) for el in func_arr]

    # -------------------------------------------------------------------------------
    # best lifting for every iteration
    if (verbose):
        print("----" * 10)
        print("AUTOMATIC LIFTING:")

    start_time = timeit.default_timer()
    func_arr = newton.auto_lifted_newton(problem,
                                         opts={"verbose": verbose,
                                               "plot": plot_auto_lift,
                                               "plot_delay": plot_delay})
    auto_time = timeit.default_timer() - start_time
    auto_conv = [float(el) for el in func_arr]

    # -------------------------------------------------------------------------------
    # heuristic lifting
    if (verbose):
        print("----" * 10)
        print("HEURISTIC + AUTO:")

    # constant initialization for all variables
    start_time = timeit.default_timer()
    start_vals = initialization.initialize_lin(init, grid)
    heur_lift = lifting.best_graph_lift(ode, R, time_points[:-1], start_vals, time_points,
                                        s_dim)
    grid["lift"] = initialization.convert_lifting(heur_lift, time_points)
    s_best = initialization.select_states(start_vals, s_dim, grid["lift"])

    # graph based heuristic lifting
    func_arr = newton.auto_lifted_newton(problem, grid["lift"], s_best,
                                         {"verbose": verbose,
                                          "plot": plot_auto_lift,
                                          "plot_delay": plot_delay})
    heur_auto_time = timeit.default_timer() - start_time
    heur_auto_conv = [float(el) for el in func_arr]
    # -------------------------------------------------------------------------------

    if (log_results):
        f = open(filename, "a")
        def_iter = str(len(default_conv) - 1)
        fs_iter = str(len(graph_conv) - 1)
        auto_iter = str(len(auto_conv) - 1)
        heur_auto_iter = str(len(heur_auto_conv) - 1)
        start_log = str(init["s_start"])
        table_list = curr_name + " & " + str(problem.lamb) + " & $" + start_log + "$ & $"
        table_list += def_iter + " (" + f"{def_time:.3f}" + ")$ & $"
        table_list += str(len(ms_conv) - 1) + " (" + f"{ms_time:.3f}" + ")$ & $"
        table_list += fs_iter + " (" + f"{graph_time:.3f}" + ")$ & $"
        table_list += auto_iter + " (" + f"{auto_time:.3f}" + ")$ & $"
        table_list += heur_auto_iter + " (" + f"{heur_auto_time:.3f}" + ")$ \\\\ \n"
        f.write(table_list)
        f.close()

    if (plot_results):
        plt.plot([i for i in range(len(default_conv))], default_conv, label="no lifting")
        plt.plot([i for i in range(len(ms_conv))], ms_conv, label="full multiple shooting",
                 linestyle=":")
        plt.plot([i for i in range(len(graph_conv))], graph_conv, label="graph lifting",
                 linestyle="-.")
        plt.plot([i for i in range(len(auto_conv))], auto_conv, label="auto lifting",
                 linestyle="--")
        plt.plot([i for i in range(len(heur_auto_conv))], heur_auto_conv, label="heuristic + auto",
                 linestyle="--")

        plt.legend()
        plt.yscale("log")
        plt.title("BVP T" + str(p))
        plt.pause(result_delay)
        plt.close()

