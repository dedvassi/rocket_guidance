# physics/gravity/central.py
import numpy as np
from models.orbit import StateVector

GM_EARTH = 3.986004418e14  # m^3/s^2

def central_gravity(state: StateVector) -> np.ndarray:
    """
    Классическое ньютоновское центральное поле.
    r: позиция [m]
    Возвращает ускорение [m/s^2]
    """
    if state.norm_r() == 0:
        raise ValueError("Position vector cannot be zero")
    return -GM_EARTH * state.r / state.norm_r() ** 3
