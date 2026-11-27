import importlib


def get_problem(problem_number, **kwargs):
    """Returns an istance of the problem class for a given problem number.

    Keyword arguments:
        problem_number  -- number of the BVP (between 19 and 33), or the module name of a
                           problem in apps/ (e.g. "lorenz96", "lotka_volterra")
        kwargs          -- (optional) passed to the constructor of the problem class
    """
    if isinstance(problem_number, str):
        curr_name = "apps." + problem_number
    else:
        str_number = str(problem_number)
        if (problem_number < 10):
            str_number = "0" + str_number
        curr_name = "apps.bvp_" + str_number
    try:
        curr_module = importlib.import_module(curr_name)
    except ModuleNotFoundError:
        raise ValueError("This problem does not exist.")
    return curr_module.Problem(**kwargs)
