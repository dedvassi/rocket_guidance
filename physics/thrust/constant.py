# physics/thrust/constant.py
import numpy as np
from models.orbit import StateVector

def constant_thrust(state: StateVector, T_CONST: float) -> np.ndarray:
    """
    Простая модель постоянной тяги.
    Можно задать вектор тяги [N] по осям.
    """
    cos_theta = np.cos(np.radians(state.theta))
    cos_psi = np.cos(np.radians(state.psi))
    sin_theta = np.sin(np.radians(state.theta))
    sin_psi = np.sin(np.radians(state.psi))
    return T_CONST * np.array([
        cos_psi * cos_theta,
        cos_psi * sin_theta,
        sin_psi
    ], dtype=float)
    # r1 = np.array([-1.015882199473744e+06,
    #                6.483542469240225e+06,
    #                9.325506483892039e+04])
    # r2 = np.array([0.0,
    #                8.298992812898258e+06,
    #                0])
    # dr = r2 - r1
    # R = dr / np.linalg.norm(dr)
    # return T_CONST * R