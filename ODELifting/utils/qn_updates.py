import casadi as cs
import numpy as np
import matplotlib.pyplot as plt


def get_exact_inverse(G, x):
    y = cs.MX.sym('y', x.shape[0])
    DG = cs.Function('DG', [y], [cs.jacobian(G(y), y)])
    DG_inv_start = cs.inv(DG(x))
    return DG_inv_start


def get_exact_jac(G, x):
    y = cs.MX.sym('y', x.shape[0])
    DG = cs.Function('DG', [y], [cs.jacobian(G(y), y)])
    DG_start = DG(x)
    return DG_start


def get_eye_init(G, x, s_dim):
    x_dim = x.shape[0]
    A = cs.DM_eye(x_dim)
    num_lifts = x_dim // s_dim

    # negative identities on off-diagonal
    for i in range(num_lifts - 1):
        A[i * s_dim:(i + 1) * s_dim, (i + 1) * s_dim:(i + 2) * s_dim] = -cs.DM_eye(s_dim)

    if (num_lifts > 1):
        # set values in last rows
        A[-s_dim:x_dim, 0:s_dim] = 0.5 * cs.DM_eye(s_dim)
        A[-s_dim:x_dim, -s_dim:x_dim] = 0.5 * cs.DM_eye(s_dim)
    print(np.array(A))
    return A


def exact_der(G, DG_inv, x, dx=None, y_old=None, y_new=None):
    y = cs.MX.sym('y', x.shape[0])
    DG = cs.Function('DG', [y], [cs.jacobian(G(y), y)])
    return cs.inv(DG(x))


def fixed_der(G, DG_inv, x, dx, y_old, y_new):
    return DG_inv


def bfgs(G, DG_inv, x, dx, y_old, y_new):
    y = y_new - y_old
    DG_inv += (dx.T @ y + y.T @ DG_inv @ y) * (dx @ dx.T) / (cs.dot(dx, y)**2)
    DG_inv -= (DG_inv @ y @ dx.T + dx @ y.T @ DG_inv) / (cs.dot(dx, y))
    return DG_inv


def sr1(G, DG_inv, x, dx, y_old, y_new):
    y = y_new - y_old
    DG_inv += (dx - DG_inv @ y) @ (dx - DG_inv @ y).T / (cs.dot(dx - DG_inv @ y, y))
    return DG_inv


def dfp(G, DG_inv, x, dx, y_old, y_new):
    y = y_new - y_old
    DG_inv += (dx @ dx.T) / (cs.dot(dx, y))
    DG_inv -= (DG_inv @ y @ y.T @ DG_inv) / (cs.dot(y, DG_inv @ y))
    return DG_inv


def broyden(G, DG_inv, x, dx, y_old, y_new):
    y = y_new - y_old
    DG_inv += ((dx - DG_inv @ y) @ dx.T @ DG_inv) / (cs.dot(dx, DG_inv @ y))
    return DG_inv


def broyden_der(DG, x, dx, y_old, y_new):
    y = y_new - y_old
    DG += (y - DG @ dx) @ dx.T / (cs.dot(dx, dx))
    return DG


def blockwise_broyden(DG, x, dx, y_old, y_new, state_dim=2):
    num_lifts = x.shape[0] // state_dim
    if (num_lifts == 1):
        return broyden_der(DG, x, dx, y_old, y_new)
    '''
    plt.title("block")
    plt.imshow(np.abs(DG), vmax=2, vmin=0, cmap="Greys")
    plt.colorbar()
    plt.pause(0.01)
    plt.clf()
    '''

    for i in range(num_lifts - 1):
        start_ind = i * state_dim
        stop_ind = (i + 1) * state_dim
        x_c = x[start_ind:stop_ind]
        dx_c = dx[start_ind:stop_ind]
        y_new_c = y_new[start_ind:stop_ind] + dx[stop_ind:stop_ind + state_dim]
        y_old_c = y_old[start_ind:stop_ind]
        DG_curr = DG[start_ind:stop_ind, start_ind:stop_ind]
        DG[start_ind:stop_ind, start_ind:stop_ind] = broyden_der(DG_curr,
                                                                 x_c, dx_c,
                                                                 y_old_c, y_new_c)
    # update block in bottom left corner
    if (num_lifts > 1):
        x_c1 = x[:state_dim]
        dx_c1 = dx[:state_dim]
        x_cn = x[-state_dim:]
        dx_cn = dx[-state_dim:]
        y_new_c = y_new[-state_dim:]
        y_old_c = y_old[-state_dim:]

        DG_curr_1 = DG[-state_dim:, :state_dim]
        DG_curr_n = DG[-state_dim:, -state_dim:]

        DG_comb = cs.horzcat(DG_curr_1, DG_curr_n)
        x_comb = cs.vertcat(x_c1, x_cn)
        dx_comb = cs.vertcat(dx_c1, dx_cn)

        DG_comb = broyden_der(DG_comb, x_comb, dx_comb, y_old_c, y_new_c)
        DG[-state_dim:, :state_dim] = DG_comb[:, :state_dim]
        DG[-state_dim:, -state_dim:] = DG_comb[:, -state_dim:]
    # print("sanity check: ", DG @ dx - (y_new - y_old))
    # print("\t :", dx)
    return DG


def blockwise_broyden_param(DG, x, dx, y_old, y_new, state_dim=2, mid=6):
    num_vars = x.shape[0] // state_dim

    """
    plt.title("block")
    plt.imshow(np.abs(DG), vmax=2, vmin=0, cmap="Greys")
    plt.colorbar()
    plt.pause(0.05)
    plt.clf()
    """

    # print("state dim: ", state_dim)
    # print("shapes: ", x.shape, dx.shape, y_old.shape, y_new.shape)

    # update block in bottom left corner
    # print(x, "\n", dx)
    for i in range(num_vars):
        # print("computing for row ", i)

        # encode the Jacobian structure via an array
        id_index = None
        if i < num_vars - 2:
            block_ind = [0, i + 1]
            id_index = i + 2
        elif i == num_vars - 2:
            block_ind = [1, mid]
        else:
            block_ind = [1, mid, i]

        # print("Update the blocks: ", block_ind, " in row ", i)

        # aggregate all components of x and dx
        x_b = []
        dx_b = []
        Block_list = []

        for k in block_ind:
            x_b += [
                x[state_dim * k:state_dim * (k + 1)]
            ]
            dx_b += [
                dx[state_dim * k:state_dim * (k + 1)]
            ]
            Block_list += [
                DG[
                    state_dim * i:state_dim * (i + 1),
                    state_dim * k:state_dim * (k + 1)
                ]
            ]

        x_comb = cs.vertcat(*x_b)
        dx_comb = cs.vertcat(*dx_b)
        DG_comb = cs.horzcat(*Block_list)

        # get the right hand side
        y_old_b = y_old[i * state_dim:(i + 1) * state_dim]
        y_new_b = y_new[i * state_dim:(i + 1) * state_dim]

        # add negative identity for the matching conditions
        if id_index is not None:
            y_new_b += dx[id_index * state_dim:(id_index + 1) * state_dim]
            DG[
                state_dim * i:state_dim * (i + 1),
                state_dim * id_index:state_dim * (id_index + 1)
            ] = -cs.DM_eye(state_dim)

        # get the right block entries and combine them to an asymmetric block row
        DG_comb = broyden_der(DG_comb, x_comb, dx_comb, y_old_b, y_new_b)

        # overwrite the blocks of DG with the new update
        counter = 0
        for k in block_ind:
            DG[
                state_dim * i:state_dim * (i + 1),
                state_dim * k:state_dim * (k + 1)
            ] = DG_comb[:, state_dim * counter:state_dim * (counter + 1)]
            counter += 1

    # print("sanity check: ", DG @ dx - (y_new - y_old))
    # print("\t :", dx)
    return DG
