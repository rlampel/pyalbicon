"""Lorenz-96 two-point BVP: a scalable nonlinear test problem with a known solution.

ODE (indices cyclic, i = 1, ..., n_y):

    y_i' = (y_{i+1} - y_{i-2}) * y_{i-1} - y_i + F

Construction of the BVP:
    1. x_ref(0) is a point on the attractor: integrate from a random start over a spin-up
       interval and discard that part.
    2. x_ref is integrated over [0, T] with the *same* discrete flow that
       utils/create_bvp.py uses (CasADi 'rk' on the grid of get_grid_details()), so x_ref is
       an exact root of the discretised residual G for every lifting on that grid.
    3. Complementary half-conditions (1-based odd components at t = 0, even ones at t = T):

           R(y(0), y(T)) = ( P_odd  (y(0) - x_ref(0)) )
                           ( P_even (y(T) - x_ref(T)) ) = 0.

Difficulty knobs:
    x_dim       n_y (>= 4), size of the problem
    F           forcing: for small F the constant state y_i = F is stable (nearly linear
                problem), F = 8 is chaotic (lambda_max ~ 1.7 for n_y = 40)
    T / lyap_times
                horizon, either directly (T) or in Lyapunov times lambda_max * T
                (lyap_times; lambda_max is estimated numerically, which requires a chaotic
                regime with lambda_max > 0)

Forward-backward ("reversed") variant (kappa is not None):

    y' = a(t) * g(y),     a(t) = kappa * sin(2 pi m t / T) + eps,     t in [0, T],

with g the Lorenz-96 right-hand side above. With A(t) = int_0^t a the solution is
y(t) = phi^g_{A(t)}(y(0)) (phi^g = flow of y' = g(y)), and

    A(t) = kappa T / (2 pi m) * (1 - cos(2 pi m t / T)) + eps t.

For m = 1 (periods, default):
In the first half (a > 0) the trajectory is pushed forward along the chaotic flow of g up to
pseudo-time A(T/2) = kappa T / pi + eps T / 2, in the second half (a < 0) it is pulled back
along the same flow, so the curvature of the pieces cancels: the map over the whole horizon is
phi^g_{eps T}, the identity for eps = 0 and only weakly nonlinear for small eps, while every
intermediate piece is strongly nonlinear (set by kappa). This is the ODE analogue of
log(exp(x)): single shooting sees an almost linear map, lifting exposes the nonlinear pieces.
x_ref(0) is still a point on the attractor of g (spin-up with the autonomous g), and the
boundary conditions are the same.
For m > 1 the horizon consists of m forward-backward cycles: over each cycle [kT/m, (k+1)T/m]
the map is phi^g_{eps T / m}, so lifting exactly at the cycle boundaries keeps the
cancellation inside every piece and splits the chaotic net map phi^g_{eps T} into m pieces,
whereas lifting at every grid node splits the cycles (with N = 10, m = 2 the boundary is t_5).
Rounding errors are amplified roughly like
exp(lambda_max * A(T/2)), so kappa should stay moderate. T must be given directly (default 1).

Default start value (get_init): s0 = x_ref(0) + init_radius * u with a random unit vector u
(seed init_seed), i.e. the setup of the distance experiments. get_reference_solution()
returns x_ref on the grid, so success can be measured as distance to x_ref, and
jacobian_condition() gives the condition number of the Jacobian of G at x_ref.
"""
import functools

import casadi as cs
import numpy as np
from . import base_class

# integrator options as in utils/create_bvp.py (CasADi 'rk' = fixed-step RK4 with the
# default number of finite elements per interval)
_INT_OPTS = {"show_eval_warnings": False, "common_options": {"show_eval_warnings": False}}


def l96_rhs(y, F):
    """Lorenz-96 right-hand side for a numpy vector y."""
    return (np.roll(y, -1) - np.roll(y, 2)) * np.roll(y, 1) - y + F


def l96_tangent(y, v):
    """Tangent linear model: Jacobian of l96_rhs at y applied to v."""
    return ((np.roll(v, -1) - np.roll(v, 2)) * np.roll(y, 1)
            + (np.roll(y, -1) - np.roll(y, 2)) * np.roll(v, 1) - v)


def _rk4_step(f, y, dt):
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@functools.lru_cache(maxsize=None)
def leading_lyapunov_exponent(x_dim, F, seed=0, spinup=50.0, t_avg=200.0, dt=0.01):
    """Estimate lambda_max of Lorenz-96 (Benettin method with one tangent vector, RK4)."""
    rng = np.random.default_rng(seed)
    y = F + 0.01 * rng.standard_normal(x_dim)
    rhs = lambda z: l96_rhs(z, F)
    for _ in range(int(round(spinup / dt))):
        y = _rk4_step(rhs, y, dt)
    v = rng.standard_normal(x_dim)
    v /= np.linalg.norm(v)
    log_growth = 0.0
    n_steps = int(round(t_avg / dt))
    for _ in range(n_steps):
        # integrate state and tangent vector together with RK4
        z = _rk4_step(lambda w: np.concatenate([l96_rhs(w[:x_dim], F),
                                                l96_tangent(w[:x_dim], w[x_dim:])]),
                      np.concatenate([y, v]), dt)
        y, v = z[:x_dim], z[x_dim:]
        nv = np.linalg.norm(v)
        log_growth += np.log(nv)
        v /= nv
    return log_growth / (n_steps * dt)


class Problem(base_class.BVP):

    def __init__(self, x_dim=40, F=8.0, T=None, lyap_times=2.0, num_lifts=10, seed=0,
                 spinup=50.0, init_radius=0.5, init_seed=None, kappa=None, eps=0.0,
                 periods=1):
        """Keyword arguments:
            x_dim       -- number of states n_y (>= 4)
            F           -- forcing parameter
            T           -- horizon; if None, T = lyap_times / lambda_max
            lyap_times  -- horizon in Lyapunov times (only used if T is None)
            num_lifts   -- number of shooting intervals of the grid
            seed        -- seed for the random start of the spin-up (choice of x_ref(0))
            spinup      -- length of the discarded spin-up interval
            init_radius -- distance of the default start value from x_ref(0)
            init_seed   -- seed of the direction of the default start value (default: seed)
            kappa       -- amplitude of the time factor a(t) = kappa sin(2 pi t / T) + eps of
                           the forward-backward variant; None: autonomous Lorenz-96
            eps         -- offset of a(t) (only used if kappa is not None); the map over the
                           whole horizon is the flow of g over pseudo-time eps * T
            periods     -- number m of forward-backward cycles of a(t) on [0, T]
        """
        base_class.BVP.__init__(self)
        if x_dim < 4:
            raise ValueError("Lorenz-96 requires x_dim >= 4.")
        self.x_dim = x_dim
        self.F = float(F)
        self.lamb = self.F  # difficulty parameter, printed by the benchmark logs
        self.num_lifts = num_lifts
        self.seed = seed
        self.spinup = spinup
        self.init_radius = init_radius
        self.init_seed = seed if init_seed is None else init_seed
        self.kappa = None if kappa is None else float(kappa)
        self.eps = float(eps)
        self.periods = int(periods)
        if self.kappa is not None and T is None:
            T = 1.0
        if T is None:
            lam = self.lyapunov_exponent()
            if lam <= 1e-2:
                raise ValueError("lambda_max = %.3g <= 0 for F = %g: the regime is not chaotic, "
                                 "specify the horizon T directly." % (lam, self.F))
            T = lyap_times / lam
        self.T = float(T)
        self._compute_reference()

    # --- reference solution ------------------------------------------------------------
    def lyapunov_exponent(self):
        """Leading Lyapunov exponent lambda_max of (x_dim, F); independent of self.seed, so
        that all instances of a sweep share the same horizon T (cached per (x_dim, F))."""
        return leading_lyapunov_exponent(self.x_dim, self.F)

    def pseudo_time(self, t):
        """A(t) = int_0^t a(s) ds: pseudo-time along the flow of g reached at time t (= t for
        the autonomous problem)."""
        t = np.asarray(t, dtype=float)
        if self.kappa is None:
            return t
        w = 2 * np.pi * self.periods / self.T
        return self.kappa / w * (1 - np.cos(w * t)) + self.eps * t

    def max_pseudo_time(self):
        """Largest pseudo-time max_t |A(t)| on [0, T] (the length of the forward stretch)."""
        return float(np.max(np.abs(self.pseudo_time(np.linspace(0, self.T, 2001)))))

    def time_points(self):
        """Grid used by the benchmarks (same formula as utils/newton.py)."""
        min_t, max_t, N = self.get_grid_details()
        return [min_t + (max_t - min_t) * i / N for i in range(N + 1)]

    def _compute_reference(self):
        # 1. point on the attractor: spin-up with RK4 (dt = 0.01) from a random start
        rng = np.random.default_rng(self.seed)
        y = self.F + rng.standard_normal(self.x_dim)
        dt = 0.01
        for _ in range(int(round(self.spinup / dt))):
            y = _rk4_step(lambda z: l96_rhs(z, self.F), y, dt)

        # 2. reference trajectory with the discrete flow of utils/create_bvp.py
        ode = self.get_ode()
        tp = self.time_points()
        nodes = [cs.DM(y)]
        for k in range(len(tp) - 1):
            Ik = cs.integrator('F', 'rk', ode, tp[k], tp[k + 1], _INT_OPTS)
            nodes.append(Ik(x0=nodes[-1])["xf"])
        self.x_ref = np.array(cs.horzcat(*nodes)).T  # shape (num_lifts + 1, x_dim)

    def get_reference_solution(self):
        """x_ref at the grid nodes, shape (num_lifts + 1, x_dim). The unlifted root is
        x_ref[0]; the root for a lifting is x_ref restricted to the lifted nodes."""
        return self.x_ref.copy()

    def jacobian_condition(self, lift=None):
        """Condition number of the Jacobian of G at x_ref for a lifting (0/1 list over the
        grid nodes; default: unlifted, i.e. single shooting)."""
        import utils.create_bvp as create_bvp
        tp = self.time_points()
        lift = lift if lift is not None else [1] + [0] * (len(tp) - 1)
        G = create_bvp.create_bvp(self.get_ode(), self.get_boundary_fct(),
                                  {"time": tp, "lift": lift}, self.x_dim)
        s = self.x_ref[[k for k in range(len(tp)) if lift[k] or k == 0]].ravel()
        S = cs.MX.sym('S', s.size)
        J = cs.Function('J', [S], [cs.jacobian(G(S), S)])
        return np.linalg.cond(np.array(J(s)))

    # --- BVP interface -----------------------------------------------------------------
    def get_ode(self):
        n = self.x_dim
        x = cs.MX.sym('x', n)
        t = cs.MX.sym('t', 1)
        ip1 = [(i + 1) % n for i in range(n)]
        im1 = [(i - 1) % n for i in range(n)]
        im2 = [(i - 2) % n for i in range(n)]
        xdot = (x[ip1] - x[im2]) * x[im1] - x + self.F
        if self.kappa is not None:  # forward-backward variant: y' = a(t) g(y)
            w = 2 * np.pi * self.periods / self.T
            xdot = (self.kappa * cs.sin(w * t) + self.eps) * xdot
        return {'x': x, 'ode': xdot, 't': t}

    def get_boundary_fct(self):
        x_start = cs.MX.sym('xs', self.x_dim)
        x_end = cs.MX.sym('xe', self.x_dim)
        odd = list(range(0, self.x_dim, 2))   # 1-based odd components y_1, y_3, ...
        even = list(range(1, self.x_dim, 2))  # 1-based even components y_2, y_4, ...
        bvs = cs.vertcat(x_start[odd] - cs.DM(self.x_ref[0, odd]),
                         x_end[even] - cs.DM(self.x_ref[-1, even]))
        R = cs.Function('R', [x_start, x_end], [bvs], ['xs', 'xe'], ['bvp'])
        return R

    def get_init(self):
        rng = np.random.default_rng(self.init_seed + 1)
        u = rng.standard_normal(self.x_dim)
        u /= np.linalg.norm(u)
        init = {}
        init["s_start"] = cs.DM(self.x_ref[0] + self.init_radius * u)
        init["s_dim"] = self.x_dim
        return init

    def get_grid_details(self):
        return 0, self.T, self.num_lifts
