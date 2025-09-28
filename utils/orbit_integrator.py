import numpy as np

def two_body_rhs(state, mu=3.986e14):
    """
    state: array([x, y, z, vx, vy, vz])
    возвращает производные [dx/dt, dy/dt, dz/dt, dvx/dt, dvy/dt, dvz/dt]
    """
    r = state[0:3]
    v = state[3:6]
    rnorm = np.linalg.norm(r)
    a = -mu * r / rnorm**3 if rnorm > 0 else np.zeros(3)
    return np.hstack((v, a))


def integrate_orbit(r_init, v_init, t_span, steps, rhs_fn):
    """
    Универсальный RK4 интегратор для орбиты
    """
    dt = t_span / (steps - 1)
    y = np.zeros((steps, 6))
    y[0,0:3] = r_init
    y[0,3:6] = v_init

    for i in range(1, steps):
        k1 = rhs_fn(y[i-1])
        k2 = rhs_fn(y[i-1] + 0.5*dt*k1)
        k3 = rhs_fn(y[i-1] + 0.5*dt*k2)
        k4 = rhs_fn(y[i-1] + dt*k3)
        y[i] = y[i-1] + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

    return y[:,0:3].tolist()