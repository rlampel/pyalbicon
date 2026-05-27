import casadi as cs
import numpy as np
import matplotlib.pyplot as plt
import utils.get_problem as get_p
import utils.create_bvp as create_bvp
import utils.initialization as initialization
import utils.quasi_newton as qn
import utils.qn_updates as qn_updates


step_control = False
verbose = False

for problem_number in range(19, 32):
    problem = get_p.get_problem(problem_number)

    ode = problem.get_ode()
    R = problem.get_boundary_fct()
    min_t, max_t, num_lifts = problem.get_grid_details()

    num_lifts = 10

    init = problem.get_init()
    s_dim = init["s_dim"]

    # define time grid
    grid = {}
    time_points = [min_t + (max_t - min_t) * i / num_lifts for i in range(num_lifts + 1)]
    grid["time"] = time_points

    s_init = initialization.initialize(init, grid, ode)

    grid["lift"] = [1 for i in range(len(time_points))]
    B_def = create_bvp.create_bvp(ode, R, grid, s_dim)
    DG_start = qn_updates.get_exact_jac(B_def, s_init)

    print(s_init)

    # default unlifted Broyden's method

    _, func_arr = qn.quasi_newton(
        B_def,
        DG_start,
        qn_updates.broyden_der,
        s_init,
        opts={
            "verbose": verbose,
            "step_control": step_control,
            "max_iter": 100
        }
    )
    default_conv = [float(el) for el in func_arr]

    # block-wise Broyden's method

    _, func_arr = qn.quasi_newton(
        B_def,
        DG_start,
        qn_updates.blockwise_broyden,
        s_init,
        opts={
            "verbose": verbose,
            "step_control": step_control,
            "max_iter": 100
        }
    )
    blockwise_conv = [float(el) for el in func_arr]

    # Plot results

    plt.plot(
        [i for i in range(len(default_conv))],
        default_conv,
        label="no lifting"
    )

    plt.plot(
        [i for i in range(len(blockwise_conv))],
        blockwise_conv,
        label="graph lifting block",
        linestyle="-."
    )

    plt.yscale("log")
    plt.legend()
    plt.show()
