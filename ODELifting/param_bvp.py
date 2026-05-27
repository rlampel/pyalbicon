import casadi as cs
import numpy as np
import matplotlib.pyplot as plt
import utils.create_bvp as create_bvp
import utils.quasi_newton as qn
import utils.qn_updates as qn_updates


step_control = False
verbose = False

x_dim = 3
p_dim = 3
t_mid = 0.5

x = cs.MX.sym('x', x_dim)
p = cs.MX.sym('p', x_dim)
t = cs.MX.sym('t', 1)


def create_random_matrix(x_dim, y_dim):
    M = cs.DM(np.random.rand(x_dim, y_dim))
    M = cs.DM.ones(x_dim, y_dim) - 2 * M
    M *= 2
    return M


def compute_all_states(init, grid, ode):
    """Initialize all values that are not contained in the current lifting via FSInit.

    Keyword arguments:
        init   --  dict containing the independent variable and dimension
        grid    -- dict containing the discretization and lifting points
        ode     -- casadi function
    """
    s_dim = init["s_dim"]
    sol = init["sol"]
    curr_p = init["p"]

    time_points = grid["time"]
    grid["lift"] = grid.get("lift", [0 for el in grid["time"]])
    lifting_points = grid["lift"]

    s_temp = sol

    curr_lift_point = 0
    all_states = cs.DM([])

    curr_s = s_temp[curr_lift_point * s_dim:(curr_lift_point + 1) * s_dim]
    all_states = cs.vertcat(all_states, curr_s)
    opts = {
        "show_eval_warnings": False,
        "common_options": {"show_eval_warnings": False}
    }

    for j in range(len(time_points) - 1):
        if (lifting_points[j + 1] == 1):
            curr_lift_point += 1
            curr_s = s_temp[curr_lift_point * s_dim:(curr_lift_point + 1) * s_dim]
        else:
            Ik = cs.integrator('F', 'rk', ode, time_points[j], time_points[j + 1], opts)
            curr_s = Ik(x0=curr_s, p=curr_p)["xf"]

        all_states = cs.vertcat(all_states, curr_s)
    return all_states


A = create_random_matrix(x_dim, x_dim)
B = create_random_matrix(x_dim, x_dim)
C = create_random_matrix(x_dim, x_dim)
D = create_random_matrix(x_dim, x_dim)
E = create_random_matrix(x_dim, x_dim)
F = create_random_matrix(x_dim, x_dim)
G = create_random_matrix(x_dim, x_dim)
a = create_random_matrix(x_dim, 1)
b = create_random_matrix(x_dim, 1)

xdot = A @ x + p
ode = {'x': x, 'ode': xdot, 't': t, 'p': p}

x_start = cs.MX.sym('xs', x_dim)
x_mid = cs.MX.sym('xm', x_dim)
x_end = cs.MX.sym('xe', x_dim)

bvm = B @ x_start + C @ x_mid - a
bvs = E @ x_start + F @ x_mid + G @ x_end * cs.dot(x_end, x_end) - b
M = cs.Function('M', [x_start, x_mid], [bvm])
R = cs.Function('R', [x_start, x_mid, x_end], [bvs])

# Grid and initialization
min_t, max_t = 0., 1.
num_lifts = 10

# define time grid
grid = {}
time_points = [
    min_t + (max_t - min_t) * i / num_lifts for i in range(num_lifts + 1)
]
grid["time"] = time_points

init = {
    "s_dim": x_dim,
    "sol": cs.DM([1.] * x_dim),
    "p": cs.DM([0.] * x_dim)
}

# initialize all lifted variables and append the parameter p
s_init = compute_all_states(init, grid, ode)
s_init = cs.vertcat(init["p"], s_init)

grid["lift"] = [1] * len(time_points)
M_def = create_bvp.create_midpoint_bvp(
    ode, R, M, t_mid, grid, x_dim, p_dim
)

# compute exact initial Jacobian
S = cs.MX.sym('S', (num_lifts + 2) * x_dim)
DG = cs.Function('DG', [S], [cs.jacobian(M_def(S), S)])
DG_start = DG(s_init)

# DG_start = cs.DM_eye(DG_start.shape[0])

# default unlifted Broyden's method

final_sol, func_arr = qn.quasi_newton(
    M_def,
    DG_start,
    qn_updates.broyden_der,
    s_init,
    opts={
        "verbose": True,
        "step_control": step_control,
        "max_iter": 100
    }
)
print(final_sol)
default_conv = [float(el) for el in func_arr]

# block-wise Broyden's method

_, func_arr = qn.quasi_newton(
    M_def,
    DG_start,
    qn_updates.blockwise_broyden_param,
    s_init,
    opts={
        "verbose": verbose,
        "step_control": step_control,
        "max_iter": 100
    }
)
blockwise_conv = [float(el) for el in func_arr]


# unlifted version

grid["lift"] = [0] * len(time_points)
grid["lift"][0] = 1
grid["lift"][5] = 0

from utils.initialization import select_states

s_init = select_states(s_init, x_dim, [1] + grid["lift"])
print(s_init)
M_unlifted = create_bvp.create_midpoint_bvp(
    ode, R, M, t_mid, grid, x_dim, p_dim
)

# compute exact initial Jacobian
S = cs.MX.sym('S', 2 * x_dim)
DG = cs.Function('DG', [S], [cs.jacobian(M_unlifted(S), S)])
DG_start = DG(s_init)

_, func_arr = qn.quasi_newton(
    M_unlifted,
    DG_start,
    qn_updates.broyden_der,
    s_init,
    opts={
        "verbose": verbose,
        "step_control": step_control,
        "max_iter": 100
    }
)
unlifted_conv = [float(el) for el in func_arr]

# Plot results

plt.plot(
    [i for i in range(len(default_conv))],
    default_conv,
    label="dense lifting"
)

plt.plot(
    [i for i in range(len(blockwise_conv))],
    blockwise_conv,
    label="graph lifting block",
    linestyle="-."
)

plt.plot(
    [i for i in range(len(unlifted_conv))],
    unlifted_conv,
    label="no lifting",
    linestyle="-."
)

plt.yscale("log")
plt.legend()
plt.show()
