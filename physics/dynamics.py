# physics/dynamics.py
from typing import Callable
import numpy as np
from models.rocket import Rocket
from models.orbit import StateVector


def rocket_dynamics(state: StateVector, rocket: Rocket, thrust_func: Callable, gravity_func: Callable, u_theta=1.0, u_psi=1.0) -> StateVector:
    """
    Правые части уравнений движения ракеты.

    state: StateVector текущего состояния
    rocket: объект Rocket с характеристиками
    thrust_func: функция, возвращающая вектор тяги [N] в данный момент времени
    gravity_func: функция, возвращающая вектор ускорения гравитации [m/s^2]

    Возвращает StateVector с производными: dr/dt, dv/dt, dm/dt
    """
    r = state.r
    v = state.v
    m = state.mass

    # Ускорение от гравитации
    a_gravity = gravity_func(state)

    # Тяга (вектор)
    thrust_vector = thrust_func(state)

    # Расход массы
    if m is not None and m > rocket.mass_dry:
        mdot = rocket.mass_flow_rate(np.linalg.norm(thrust_vector))
    else:
        mdot = 0.0

    # Ускорение от тяги
    a_thrust = thrust_vector / m if m is not None and m > rocket.mass_dry else np.zeros(3)

    # Собираем производные
    drdt = v
    dvdt = a_gravity + a_thrust
    dmdt = -mdot
    thetadot = u_theta        # НУЖНО ДОПИСАТЬ СЮДА УПРАВЛЕНИЕ УГЛАМИ
    psidot = u_psi

    return StateVector(r=drdt, v=dvdt, mass=dmdt, theta=thetadot, psi=psidot)
