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


def create_bvp(ode, R, grid, x_dim, plugin='rk', int_opts=None):
    """Create a boundary value function from given ODE, boundary function R, and time grid.

    Keyword arguments:
        ode     -- casadi function that describes the ODE
        R       -- boundary function
        grid    -- dict that contains the discretization and the lifting points
        x_dim   -- dimension of the states
        plugin  -- (optional) integrator plugin, default fixed-step 'rk'
        int_opts -- (optional) integrator options, default: warnings turned off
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
        opts = int_opts if int_opts is not None else {
            "show_eval_warnings": False, "common_options": {"show_eval_warnings": False}}
        t_curr, t_next = time_points[k], time_points[k + 1]
        # integrate to next possible lifting point
        Ik = cs.integrator('F', plugin, ode, t_curr, t_next, opts)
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
    # Newton solvers use G.segment_jacobian() (see segment_jacobian) instead of
    # differentiating G as a whole; built lazily, since it costs a symbolic differentiation
    G.segment_jacobian = lambda: segment_jacobian(ode, R, grid, x_dim, plugin, int_opts)
    return G


def segment_jacobian(ode, R, grid, x_dim, plugin='rk', int_opts=None):
    """Jacobian of create_bvp(ode, R, grid, x_dim, plugin, int_opts) as a casadi Function
    S -> J, assembled from the sensitivities of the single shooting stretches.

    With lifted nodes s_0, ..., s_m and the stretch maps x_end_j = Phi_j(s_j) (integration
    from s_j to the next lifted node, resp. to t_N for j = m), J has the block structure
        row j < m:  [... A_j  -I ...]           A_j = dPhi_j/ds_j
        row m:      [R_a, 0, ..., 0, R_b A_m]   (R_a + R_b A_0 if m = 0)
    with R_a, R_b the derivatives of R(s_0, x_end_m) w.r.t. its two arguments.
    cs.jacobian on G as a whole needs 2 x_dim seed directions as soon as one node is lifted
    (neighbouring nodes share a matching row, so their columns cannot be coloured together),
    and every seed direction runs through all integrators. Here each A_j needs x_dim
    directions through its own stretch only, i.e. x_dim directions over the horizon in
    total: a lifted Jacobian costs about as much as the single shooting Jacobian.
    """
    time_points = grid["time"]
    N = len(time_points) - 1
    lifting_points = grid.get("lift", [0] * (N + 1))
    opts = int_opts if int_opts is not None else {
        "show_eval_warnings": False, "common_options": {"show_eval_warnings": False}}

    nodes = [cs.MX.sym('S_0', x_dim)]  # lifted variables, the input of the Jacobian
    blocks = []  # A_j as expressions of nodes[j]
    s = cs.MX.sym('s', x_dim)  # input of the current stretch map
    x = s
    for k in range(N):
        Ik = cs.integrator('F', plugin, ode, time_points[k], time_points[k + 1], opts)
        x = Ik(x0=x)["xf"]
        if lifting_points[k + 1] or k == N - 1:  # stretch ends at a lifted node or at t_N
            Phi = cs.Function('Phi', [s], [x, cs.jacobian(x, s)])
            x_end, A = Phi(nodes[-1])
            blocks.append(A)
            if lifting_points[k + 1]:
                nodes.append(cs.MX.sym('S_' + str(k + 1), x_dim))
                x_end = nodes[-1]  # stretch from a lifted t_N: Phi = id
                s = cs.MX.sym('s', x_dim)
                x = s
    if lifting_points[N]:
        blocks.append(cs.MX.eye(x_dim))
    m = len(nodes) - 1

    a, b = cs.MX.sym('a', x_dim), cs.MX.sym('b', x_dim)
    Rab = R(a, b)
    dR = cs.Function('dR', [a, b], [cs.jacobian(Rab, a), cs.jacobian(Rab, b)])
    R_a, R_b = dR(nodes[0], x_end)
    last = R_b @ blocks[m]

    zero, eye = cs.MX(x_dim, x_dim), cs.MX.eye(x_dim)
    rows = [[blocks[j] if c == j else (-eye if c == j + 1 else zero) for c in range(m + 1)]
            for j in range(m)]
    rows.append([R_a + last] if m == 0 else [R_a] + [zero] * (m - 1) + [last])
    return cs.Function('DG', [cs.vertcat(*nodes)], [cs.blockcat(rows)])


def jacobian_function(G):
    """Jacobian of G as a casadi Function x -> J: the segment-wise one if G comes from
    create_bvp, else cs.jacobian of G as a whole."""
    builder = getattr(G, "segment_jacobian", None)
    if builder is not None:
        return builder()
    y = cs.MX.sym('y', G.size1_in(0))
    return cs.Function('J', [y], [cs.jacobian(G(y), y)])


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
        # Ik = cs.integrator('F', 'rk', ode, t_curr, t_next, opts)
        Ik = cs.integrator('F', 'cvodes', ode, t_curr, t_next, opts)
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


