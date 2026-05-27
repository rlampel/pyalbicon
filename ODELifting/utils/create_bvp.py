import casadi as cs
import numpy as np


def get_next_time_point(curr_time, time_points):
    """Get the next time point from an array that comes after the current time.

    Keyword arguments:
        curr_time   -- current time point
        time_points -- list of all time points
    """
    for t in time_points:
        if (curr_time < t and not np.isclose(curr_time, t)):
            return t
    return -1


def create_bvp(ode, R, grid, x_dim):
    """Create a boundary value function from given ODE, boundary function R, and time grid.

    Keyword arguments:
        ode     -- casadi function that describes the ODE
        R       -- boundary function
        grid    -- dict that contains the discretization and the lifting points
        x_dim   -- dimension of the states
    """
    time_points = grid["time"]  # possible lifting points
    N = len(time_points) - 1
    # binary decision whether to lift at a time point
    lifting_points = grid.get("lift", [0] * (N + 1))
    RHS = cs.DM([])
    Sk = cs.MX.sym('S_0', x_dim)

    S = Sk  # lifted input
    Sk_temp = Sk
    for k in range(N):
        # turn off warning messages, especially for plotting the heatmap
        opts = {"show_eval_warnings": False, "common_options": {"show_eval_warnings": False}}
        t_curr, t_next = time_points[k], time_points[k + 1]
        # integrate to next possible lifting point
        Ik = cs.integrator('F', 'rk', ode, t_curr, t_next, opts)
        Sk_end = Ik(x0=Sk_temp)["xf"]
        if lifting_points[k + 1]:
            # introduce new lifted variable
            Sk_temp = cs.MX.sym('S_' + str(k + 1), x_dim)
            S = cs.vertcat(S, Sk_temp)
            RHS = cs.vertcat(RHS, Sk_end - Sk_temp)
        else:
            Sk_temp = Sk_end

    RHS = cs.vertcat(RHS, R(Sk, Sk_temp))
    G = cs.Function('G', [S], [RHS])
    return G


def create_midpoint_bvp(ode, R, M, t_mid, grid, x_dim, p_dim):
    """Create a boundary value function with a parameter-dependent ODE and an additional midpoint.

    Keyword arguments:
        ode     -- casadi function/dict describing the ODE with state x and parameter p
        R       -- boundary function R(x_0, x_end)
        M       -- midpoint condition M(x_mid, p) evaluated at t_mid
        t_mid   -- time at which M is evaluated (must coincide with a point in grid["time"])
        grid    -- dict that contains the discretization and the lifting points
        x_dim   -- dimension of the states
        p_dim   -- dimension of the parameter p
    """
    time_points = grid["time"]
    N = len(time_points) - 1
    lifting_points = grid.get("lift", [0] * (N + 1))
    RHS = cs.DM([])
    Sk = cs.MX.sym('S_0', x_dim)
    p = cs.MX.sym('p', p_dim)

    S = Sk
    Sk_temp = Sk
    x_mid = Sk if np.isclose(time_points[0], t_mid) else None

    for k in range(N):
        opts = {"show_eval_warnings": False, "common_options": {"show_eval_warnings": False}}
        t_curr, t_next = time_points[k], time_points[k + 1]
        Ik = cs.integrator('F', 'rk', ode, t_curr, t_next, opts)
        Sk_end = Ik(x0=Sk_temp, p=p)["xf"]

        if lifting_points[k + 1]:
            Sk_temp = cs.MX.sym('S_' + str(k + 1), x_dim)
            S = cs.vertcat(S, Sk_temp)
            RHS = cs.vertcat(RHS, Sk_end - Sk_temp)

        else:
            Sk_temp = Sk_end

        if np.isclose(t_next, t_mid):
            x_mid = Sk_temp

    if x_mid is not None:
        RHS = cs.vertcat(RHS, M(Sk, x_mid))
    RHS = cs.vertcat(RHS, R(Sk, x_mid, Sk_temp))
    S = cs.vertcat(p, S)
    G = cs.Function('G', [S], [RHS])
    return G


def create_condensing_bvp(ode, R, grid, x_dim):
    """Create a list of component functions from given ODE, boundary function R, and time grid.

    Keyword arguments:
        ode     -- casadi function that describes the ODE
        R       -- boundary function
        grid    -- dict that contains the discretization and the lifting points
        x_dim   -- dimension of the states
    """
    time_points = grid["time"]  # possible lifting points
    N = len(time_points) - 1
    # binary decision whether to lift at a time point
    lifting_points = grid.get("lift", [0] * (N + 1))
    func_list = []  # output list of casadi component functions
    Sk = cs.MX.sym('S', x_dim)
    Sk_temp = Sk

    for k in range(N):
        # turn off warning messages, especially for plotting the heatmap
        opts = {"show_eval_warnings": False, "common_options": {"show_eval_warnings": False}}
        t_curr, t_next = time_points[k], time_points[k + 1]
        # integrate to next possible lifting point
        Ik = cs.integrator('F', 'rk', ode, t_curr, t_next, opts)
        Sk_end = Ik(x0=Sk_temp)["xf"]
        if lifting_points[k + 1]:
            # add integrator function to func_list
            Curr_Int_func = cs.Function('Curr_Int', [Sk], [Sk_end])
            func_list += [Curr_Int_func]
            # introduce new lifted variable
            Sk = cs.MX.sym('S_' + str(k + 1), x_dim)
            Sk_temp = Sk
        else:
            Sk_temp = Sk_end

    # add the integration up to the final time point to R
    S0 = cs.MX.sym('S0', x_dim)
    RF = cs.Function('RF', [S0, Sk], [R(S0, Sk_temp)])

    return func_list, RF


