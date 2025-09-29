# physics/integrators.py
from typing import Callable
from models.orbit import StateVector
import numpy as np

def rk4_step(state: StateVector, dt: float, deriv_func: Callable, *args, **kwargs) -> StateVector:
    """
    Один шаг интеграции методом Рунге-Кутты 4 порядка.
    deriv_func(state, *args, **kwargs) -> StateVector
    """
    k1 = deriv_func(state, *args, **kwargs)
    k2 = deriv_func(StateVector(state.r + 0.5*dt*k1.r,
                                state.v + 0.5*dt*k1.v,
                                state.mass + 0.5*dt*k1.mass,
                                state.theta + 0.5*dt*k1.theta,
                                state.psi + 0.5*dt*k1.psi), *args, **kwargs)

    k3 = deriv_func(StateVector(state.r + 0.5*dt*k2.r,
                                state.v + 0.5*dt*k2.v,
                                state.mass + 0.5*dt*k2.mass,
                                state.theta + 0.5*dt*k2.theta,
                                state.psi + 0.5*dt*k2.psi), *args, **kwargs)

    k4 = deriv_func(StateVector(state.r + dt*k3.r,
                                state.v + dt*k3.v,
                                state.mass + dt*k3.mass,
                                state.theta + dt*k3.theta,
                                state.psi + dt*k3.psi), *args, **kwargs)

    r_new = state.r + dt/6.0*(k1.r + 2*k2.r + 2*k3.r + k4.r)
    v_new = state.v + dt/6.0*(k1.v + 2*k2.v + 2*k3.v + k4.v)
    m_new = state.mass + dt/6.0*(k1.mass + 2*k2.mass + 2*k3.mass + k4.mass)
    theta_new = state.theta + dt/6.0*(k1.theta + 2*k2.theta + 2*k3.theta + k4.theta)
    psi_new = state.psi + dt/6.0*(k1.psi + 2*k2.psi + 2*k3.psi + k4.psi)

    # нормализация в нужные диапазоны
    theta_new = ((theta_new + 90) % 180) - 90  # (-90; 90]
    psi_new = ((psi_new + 180) % 360) - 180  # (-180; 180]

    return StateVector(r=r_new, v=v_new, mass=m_new, theta=theta_new, psi=psi_new)
