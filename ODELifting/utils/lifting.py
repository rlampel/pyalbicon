import numpy as np
from . import initialization

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from concurrent.futures import ProcessPoolExecutor

_global_ode = None


def _remove_nan(arr):
    arr[np.isnan(arr)] = np.inf
    return arr


def _compute_state(args):
    ode = _global_ode
    i, starting_time, starting_vals, x_dim, time_points = args
    temp_grid = {"time": [t for t in time_points if t >= starting_time]}
    temp_init = {"s_start": starting_vals[i * x_dim:(i + 1) * x_dim], "s_dim": x_dim}
    int_vals = initialization.initialize(temp_init, temp_grid, ode, "auto")
    return i, _remove_nan(np.reshape(int_vals, (-1, x_dim)))


def best_graph_lift(
    ode, R, starting_times, starting_vals, time_points, x_dim,
    verbose=False, return_state_indx=False, parallel=True, max_workers=None
):
    """Compute the lifting with the optimal residual contraction for a BVP.

    Keyword arguments:
        ode             -- casadi function that describes the ODE
        R               -- boundary function
        starting_times  -- times at which the candidates for the intermediate variables are
                           introduced (ordered list with ascending entries)
        starting_vals   -- candidate values for the intermediate variables that are introduced
                           at the time points given in starting_times
        time_points     -- times for possible lifting points
        x_dim           -- dimension of the states
        verbose         -- print additional information
        return_state_indx -- return the index of the best new candidate for a lifting point
                             (if there are multiple candidates at one time point)
        parallel        -- enables parallel computation for FSInit
        max_workers     -- maximum number of parallel workers (only if parallel=True)
    """
    eps = 1e-16  # edges with weight 0 do not exist in the graph, so all weights get eps added

    if parallel:
        global _global_ode
        _global_ode = ode
        tasks = [(i, starting_times[i], starting_vals, x_dim, time_points)
                 for i in range(len(starting_times))]
        states = [None] * len(starting_times)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for i, int_vals in executor.map(_compute_state, tasks):
                states[i] = int_vals
    else:
        states = []
        for i in range(len(starting_times)):
            temp_grid = {"time": [t for t in time_points if t >= starting_times[i]]}
            temp_init = {"s_start": starting_vals[i * x_dim:(i + 1) * x_dim], "s_dim": x_dim}
            int_vals = initialization.initialize(temp_init, temp_grid, ode, "auto")
            states.append(_remove_nan(np.reshape(int_vals, (-1, x_dim))))

    # Precompute the number of candidates introduced at each time point
    counts = [int(np.sum(np.isclose(starting_times, t))) for t in time_points]

    num_nodes = 1
    incidence = np.zeros((num_nodes, num_nodes))

    # A "layer" contains all graph vertices belonging to a certain time point.
    times = [0]
    candidate_times = [0]
    curr_candidates = 0
    num_curr_candidates = 0
    num_lift_points = len(time_points) - 1

    if return_state_indx:
        state_indices = [0]
        candidate_indices = [0]

    for curr_lift_point in range(num_lift_points):
        num_curr_candidates += counts[curr_lift_point]

        next_time = time_points[curr_lift_point + 1]
        num_new_nodes = counts[curr_lift_point + 1]
        num_candidates_next_layer = num_curr_candidates + num_new_nodes

        candidate_times += [next_time] * num_new_nodes
        times += candidate_times

        if return_state_indx:
            candidate_indices += list(range(num_new_nodes))
            state_indices += candidate_indices

        incidence = np.pad(incidence, ((0, num_candidates_next_layer),
                                       (0, num_candidates_next_layer)))

        for j in range(curr_candidates, curr_candidates + num_curr_candidates):
            incidence[j, num_curr_candidates + j] = eps

            start_index = curr_candidates + 2 * num_curr_candidates
            stop_index = start_index + num_new_nodes
            for k in range(start_index, stop_index):
                indx = k - curr_candidates - num_curr_candidates
                s_old = states[j - curr_candidates][-(num_lift_points - curr_lift_point)]
                s_new = states[indx][0]
                dist = np.linalg.norm(s_old - s_new) ** 2
                if np.isnan(dist):
                    dist = np.inf
                incidence[j, k] = dist + eps

        curr_candidates += num_curr_candidates

    num_candidates_last_layer = len(starting_times)
    incidence = np.pad(incidence, ((0, 1), (0, 1)))
    start_val = states[0][0]
    start_index = len(incidence) - 1 - num_candidates_last_layer
    for m in range(num_candidates_last_layer):
        end_val = states[m][-1]
        err = np.linalg.norm(R(start_val, end_val)) ** 2
        if np.isnan(err):
            err = np.inf
        incidence[start_index + m, -1] = err + eps

    graph = csr_matrix(incidence)
    best_lifting_points = get_shortest_path(graph, times, verbose)

    if return_state_indx:
        best_state_indices = [0]
        for i in range(1, len(best_lifting_points)):
            if best_lifting_points[i] != best_lifting_points[i - 1]:
                best_state_indices.append(state_indices[i])
        return np.unique(best_lifting_points), best_state_indices

    return np.unique(best_lifting_points)


def get_shortest_path(graph, times, verbose=False):
    """Compute the shortest path in the graph and return the corresponding lifting times.

    Keyword arguments:
        graph   -- graph for which we want to compute a shortest path
        times   -- time points that correspond to the candidates for intermediate variables
    """
    total_times = times + [1]
    _, predecessors = shortest_path(csgraph=graph, directed=True, indices=[0],
                                    return_predecessors=True)
    predecessors = predecessors.flatten()
    curr_ind = int(predecessors[-1])
    lifting_points = []
    while curr_ind >= 0:
        lifting_points = [total_times[curr_ind]] + lifting_points
        curr_ind = int(predecessors[curr_ind])
    return lifting_points
