import numpy as np
from scipy.optimize import minimize
from models.orbit import StateVector
from physics.dynamics import rocket_dynamics


class TrajectoryOptimizer:
    def __init__(self, rocket, thrust_func, gravity_func, t0, tf, N=10):
        """
        rocket        : Rocket
        thrust_func   : Callable(state) -> np.ndarray
        gravity_func  : Callable(state) -> np.ndarray
        t0, tf        : float, начальное и конечное время
        N             : число узлов коллокации
        """
        self.rocket = rocket
        self.thrust_func = thrust_func
        self.gravity_func = gravity_func
        self.t_nodes = np.linspace(t0, tf, N)
        self.N = N
        self.u_max = np.radians(rocket.angular_rate_limit_deg)

    # ---------- упаковка/распаковка ----------
    def unpack(self, vars):
        """
        [r(N*3), v(N*3), m(N), theta(N), psi(N), u_theta(N), u_psi(N)]
        """
        N = self.N
        r = vars[0:3*N].reshape((N, 3))
        v = vars[3*N:6*N].reshape((N, 3))
        m = vars[6*N:7*N]
        theta = vars[7*N:8*N]
        psi = vars[8*N:9*N]
        u_theta = vars[9*N:10*N]
        u_psi = vars[10*N:11*N]
        return r, v, m, theta, psi, u_theta, u_psi

    def pack(self, r, v, m, theta, psi, u_theta, u_psi):
        return np.hstack([r.flatten(), v.flatten(), m, theta, psi, u_theta, u_psi])

    # ---------- динамика ----------
    def dynamics_residual(self, vars):
        """Остатки динамики через трапецоидное правило + rocket_dynamics."""
        r, v, m, theta, psi, u_theta, u_psi = self.unpack(vars)
        N = self.N
        res = []

        for i in range(N - 1):
            dt = self.t_nodes[i+1] - self.t_nodes[i]

            # состояние i
            s_i = StateVector(r=r[i], v=v[i], mass=m[i], theta=theta[i], psi=psi[i])
            ds_i = rocket_dynamics(
                s_i, self.rocket, self.thrust_func, self.gravity_func,
                u_theta[i], u_psi[i]
            )

            # состояние i+1
            s_next = StateVector(r=r[i+1], v=v[i+1], mass=m[i+1], theta=theta[i+1], psi=psi[i+1])
            ds_next = rocket_dynamics(
                s_next, self.rocket, self.thrust_func, self.gravity_func,
                u_theta[i+1], u_psi[i+1]
            )

            # трапецоидные остатки
            res.extend(((r[i+1] - r[i]) / dt - 0.5*(ds_i.r + ds_next.r)))
            res.extend(((v[i+1] - v[i]) / dt - 0.5*(ds_i.v + ds_next.v)))
            res.append((m[i+1] - m[i]) / dt - 0.5*(ds_i.mass + ds_next.mass))
            res.append((theta[i+1] - theta[i]) / dt - 0.5*(ds_i.theta + ds_next.theta))
            res.append((psi[i+1] - psi[i]) / dt - 0.5*(ds_i.psi + ds_next.psi))

        return np.array(res)

    # ---------- целевая функция ----------
    def objective(self, vars, r_target, v_target):
        r, v, _, _, _, _, _ = self.unpack(vars)
        return np.sum((r[-1] - r_target)**2) + np.sum((v[-1] - v_target)**2)

    # ---------- solve ----------
    def solve(self, state0, r_target, v_target, alpha=1e-3):
        N = self.N

        # начальные приближения (углы оставляем постоянными)
        r_guess = np.linspace(state0.r, r_target, N)
        v_guess = np.linspace(state0.v, v_target, N)
        m_guess = np.linspace(state0.mass, self.rocket.mass_dry, N)
        theta_guess = np.full(N, state0.theta)
        psi_guess = np.full(N, state0.psi)
        u_theta_guess = np.zeros(N)
        u_psi_guess = np.zeros(N)

        x0 = self.pack(r_guess, v_guess, m_guess, theta_guess, psi_guess, u_theta_guess, u_psi_guess)

        # ограничения динамики
        cons = [{'type': 'eq', 'fun': self.dynamics_residual}]

        # границы
        total_vars = len(x0)
        lb = np.full(total_vars, -np.inf)
        ub = np.full(total_vars, np.inf)

        # theta ∈ (-90, 90], psi ∈ (-180, 180]
        lb[7 * N:8 * N] = np.radians(-90)
        ub[7 * N:8 * N] = np.radians(90)
        lb[8 * N:9 * N] = np.radians(-180)
        ub[8 * N:9 * N] = np.radians(180)

        # ограничения на угловые скорости
        lb[9 * N:10 * N] = -self.u_max
        ub[9 * N:10 * N] = self.u_max
        lb[10 * N:11 * N] = -self.u_max
        ub[10 * N:11 * N] = self.u_max

        bounds = list(zip(lb, ub))

        # новая целевая функция с регуляризатором
        def objective_reg(vars):
            r, v, _, _, _, u_theta, u_psi = self.unpack(vars)
            J_terminal = np.sum((r[-1] - r_target) ** 2) + np.sum((v[-1] - v_target) ** 2)
            J_reg = alpha * (np.sum(u_theta ** 2) + np.sum(u_psi ** 2))
            return J_terminal + J_reg

        # логгер для промежуточного вывода
        callback_log = []

        def callback(xk, *args, **kwargs):
            J = objective_reg(xk)
            callback_log.append(J)
            if len(callback_log) % 10 == 0:
                print(f"Iter {len(callback_log) * 10}: objective = {J:.2f}")

        res = minimize(
            objective_reg,
            x0,
            method="trust-constr",
            constraints=cons,
            bounds=bounds,
            options={'maxiter': 2000, 'verbose': 2},
            callback=callback
        )

        print("Optimization log (last 10 values):", callback_log[-10:])
        return res
