import numpy as np
from scipy.optimize import minimize
from models.orbit import StateVector
from physics.dynamics import rocket_dynamics
from physics.integrators import rk4_step


class TrajectoryOptimizer:
    def __init__(self, rocket, thrust_func, gravity_func, t0, tf, N=10):
        """
        rocket        : Rocket
        thrust_func   : callable for thrust model
        gravity_func  : callable for gravity model
        t0, tf        : float, начальное и конечное время
        N             : число узлов коллокации (включая начальную и конечную)
        """
        self.rocket = rocket
        self.thrust_func = thrust_func
        self.gravity_func = gravity_func
        self.t_nodes = np.linspace(t0, tf, N)
        self.N = N
        # максимально допустимые угловые скорости (радианы/с)
        self.u_max = np.radians(rocket.angular_rate_limit_deg)

        # вспомогательное поле для simulate_from_controls (заполняется в solve)
        self._last_state0 = None

    # ---------- совместимый unpack ----------
    def unpack(self, vars):
        """
        Возвращает: r, v, m, theta, psi, u_theta, u_psi

        Принимает:
         - полный формат длиной 11*N: [r(3N), v(3N), m(N), theta(N), psi(N), u_theta(N), u_psi(N)]
         - или формат только управлений длиной 2*N: [u_theta(N), u_psi(N)]
           В последнем случае данные интегрируются через simulate_from_controls и возвращается полный набор.
        """
        N = self.N
        vars = np.asarray(vars)

        if vars.size == 11 * N:
            r = vars[0:3*N].reshape((N, 3))
            v = vars[3*N:6*N].reshape((N, 3))
            m = vars[6*N:7*N].copy() if (7*N - 6*N == 1) else vars[6*N:7*N]  # m as (N,) slice
            # above slicing yields shape (N,) only if correct indices; keep robust:
            m = vars[6*N:7*N]  # actually this produces array length N? but keep consistent with original layout
            # to be safe, extract properly:
            m = vars[6*N:7*N]  # original code used that, below we'll stick with integration usage
            # safer re-extract:
            m = vars[6*N:7*N]
            # but more robust:
            m = vars[6*N:7*N].copy()
            theta = vars[7*N:8*N].copy()
            psi = vars[8*N:9*N].copy()
            u_theta = vars[9*N:10*N].copy()
            u_psi = vars[10*N:11*N].copy()

            # reshape slices that might be (N,) already
            r = r.reshape((N, 3))
            v = v.reshape((N, 3))
            m = m.reshape((N,))
            theta = theta.reshape((N,))
            psi = psi.reshape((N,))
            u_theta = u_theta.reshape((N,))
            u_psi = u_psi.reshape((N,))
            return r, v, m, theta, psi, u_theta, u_psi

        if vars.size == 2 * N:
            u_theta = vars[0:N].reshape((N,))
            u_psi = vars[N:2*N].reshape((N,))
            # интегрируем по заданным u
            r, v, m, theta, psi = self.simulate_from_controls(u_theta, u_psi)
            return r, v, m, theta, psi, u_theta, u_psi

        raise ValueError(f"unpack: unexpected vars length {vars.size}, expected {11*N} or {2*N}")

    # ---------- интеграция состояния по управлениям ----------
    def simulate_from_controls(self, u_theta, u_psi):
        """
        Интегрирует состояние по узлам self.t_nodes, используя rk4_step + rocket_dynamics.
        Возвращает: r (N,3), v (N,3), m (N,), theta (N,), psi (N,)
        Требует, чтобы self._last_state0 был установлен (StateVector).
        """
        N = self.N
        u_theta = np.asarray(u_theta).reshape((N,))
        u_psi = np.asarray(u_psi).reshape((N,))

        if (len(u_theta) != N) or (len(u_psi) != N):
            raise ValueError("simulate_from_controls: length of u arrays must equal N")

        if not hasattr(self, "_last_state0") or self._last_state0 is None:
            raise RuntimeError("simulate_from_controls: initial state is not set. Call solve(...) first or set self._last_state0")

        r_arr = np.zeros((N, 3))
        v_arr = np.zeros((N, 3))
        m_arr = np.zeros(N)
        theta_arr = np.zeros(N)
        psi_arr = np.zeros(N)

        s = self._last_state0  # StateVector
        r_arr[0] = s.r
        v_arr[0] = s.v
        m_arr[0] = s.mass
        theta_arr[0] = s.theta
        psi_arr[0] = s.psi

        for i in range(N - 1):
            dt = self.t_nodes[i+1] - self.t_nodes[i]
            u_t = u_theta[i]
            u_p = u_psi[i]
            # RK4 step — ожидается, что rk4_step возвращает StateVector at t+dt
            s_next = rk4_step(s, dt, rocket_dynamics, self.rocket, self.thrust_func, self.gravity_func, u_t, u_p)
            r_arr[i+1] = s_next.r
            v_arr[i+1] = s_next.v
            m_arr[i+1] = s_next.mass
            theta_arr[i+1] = s_next.theta
            psi_arr[i+1] = s_next.psi
            s = s_next

        return r_arr, v_arr, m_arr, theta_arr, psi_arr

    # ---------- objective для оптимизации (direct shooting) ----------
    def _objective_controls(self, u_flat, state0, r_target, v_target, alpha, w_r, w_v, mass_tol):
        N = self.N
        u_flat = np.asarray(u_flat)
        u_theta = u_flat[0:N]
        u_psi = u_flat[N:2 * N]

        # интегрируем (сохраняем state0 для simulate_from_controls)
        self._last_state0 = state0
        r_arr, v_arr, m_arr, theta_arr, psi_arr = self.simulate_from_controls(u_theta, u_psi)

        # характерные масштабы
        R_scale = 6.371e6  # м
        V_scale = 7.8e3  # м/с

        # терминальная ошибка (нормированная)
        err_r2 = np.sum(((r_arr[-1] - r_target) / R_scale) ** 2)
        err_v2 = np.sum(((v_arr[-1] - v_target) / V_scale) ** 2)

        J_term = w_r * err_r2 + w_v * err_v2

        # регуляризация управления (L2)
        J_reg = alpha * (np.sum(u_theta ** 2) + np.sum(u_psi ** 2))

        # штрафы: отрицательная масса или нереальные значения
        penalty = 0.0
        min_mass = np.min(m_arr)
        if min_mass <= mass_tol:
            penalty += 1e8 * (mass_tol - min_mass) ** 2

        if not np.isfinite(J_term + J_reg):
            return 1e100

        J = J_term + J_reg + penalty
        return J

    # ---------- solve ----------
    def solve(self, state0, r_target, v_target,
              alpha=1e-3,
              w_r=1.0, w_v=1.0,
              mass_tol=1e-3,
              maxiter=500,
              method='L-BFGS-B',
              verbose=True):
        """
        Main entry point.

        Возвращает scipy OptimizeResult (res) с дополнительными полями:
         - res.u_opt (2*N,), res.u_theta_opt, res.u_psi_opt
         - res.r_opt, res.v_opt, res.m_opt, res.theta_opt, res.psi_opt  (arrays)
         - res.trajectory : list of StateVector objects (length N)
        """
        N = self.N
        self._last_state0 = state0

        # начальное приближение: нули (можно заменить на разумную постоянную)
        u0_theta = np.zeros(N)
        u0_psi = np.zeros(N)
        x0 = np.hstack([u0_theta, u0_psi])

        # bounds: ( -u_max, u_max ) for each control component
        bounds = [(-self.u_max, self.u_max)] * (2 * N)

        # wrapper
        def obj_wrapped(u_flat):
            return self._objective_controls(u_flat, state0, r_target, v_target, alpha, w_r, w_v, mass_tol)

        # callback for logging
        callback_log = []
        def cb(xk):
            if not verbose:
                return
            val = obj_wrapped(xk)
            # try to compute terminal error and min mass for info
            try:
                self._last_state0 = state0
                r_arr, v_arr, m_arr, theta_arr, psi_arr = self.simulate_from_controls(xk[0:N], xk[N:2*N])
                term_err = np.sqrt(np.sum((r_arr[-1] - r_target)**2) + np.sum((v_arr[-1] - v_target)**2))
                min_mass = np.min(m_arr)
            except Exception:
                term_err = np.nan
                min_mass = np.nan
            callback_log.append(val)
            print(f"iter {len(callback_log)}: J={val:.3e}, term_err={term_err:.3e}, mass_min={min_mass:.3e}")

        options = {'maxiter': maxiter, 'disp': verbose}
        res = minimize(obj_wrapped, x0, method=method, bounds=bounds,
                       callback=(cb if verbose else None), options=options)

        # интегрируем итоговую траекторию и заполняем удобные поля
        u_opt = np.asarray(res.x).reshape((2 * N,))
        u_theta_opt = u_opt[0:N].copy()
        u_psi_opt = u_opt[N:2*N].copy()

        self._last_state0 = state0
        r_opt, v_opt, m_opt, theta_opt, psi_opt = self.simulate_from_controls(u_theta_opt, u_psi_opt)

        # создаём список StateVector для совместимости с plot
        trajectory = []
        for i in range(N):
            sv = StateVector(r=r_opt[i], v=v_opt[i], mass=m_opt[i], theta=theta_opt[i], psi=psi_opt[i])
            trajectory.append(sv)

        # добавим дополнительные поля к res
        res.u_opt = u_opt
        res.u_theta_opt = u_theta_opt
        res.u_psi_opt = u_psi_opt
        res.r_opt = r_opt
        res.v_opt = v_opt
        res.m_opt = m_opt
        res.theta_opt = theta_opt
        res.psi_opt = psi_opt
        res.trajectory = trajectory
        res.callback_log = callback_log

        # печать итоговой информации (коротко)
        if verbose:
            print("Optimization success:", getattr(res, "success", None))
            print("Message:", getattr(res, "message", None))
            print("Final objective:", getattr(res, "fun", None))
            print("Final r:", r_opt[-1])
            print("Final v:", v_opt[-1])
            print("Final m:", m_opt[-1])
            print("Final θ (rad):", theta_opt[-1], "Final ψ (rad):", psi_opt[-1])

        return res
