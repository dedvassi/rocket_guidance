import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


def get_position(s):
    """Возвращает координаты (x, y, z) для объекта s"""
    if hasattr(s, 'r'):
        return s.r[0], s.r[1], s.r[2]
    elif isinstance(s, dict) and all(k in s for k in ('rx', 'ry', 'rz')):
        return s['rx'], s['ry'], s['rz']
    else:
        raise ValueError("Неизвестный формат состояния")


def plot_trajectory_and_orbits(trajectory, orbit1=None, orbit2=None, show=True):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Траектория
    traj_coords = np.array([get_position(s) for s in trajectory])
    ax.plot(traj_coords[:, 0], traj_coords[:, 1], traj_coords[:, 2], color='red', label='Trajectory')

    # Орбита 1
    if orbit1 is not None:
        orbit1 = np.array(orbit1)
        ax.plot(orbit1[:, 0], orbit1[:, 1], orbit1[:, 2], color='blue', linestyle='--', label='Orbit 1')

    # Орбита 2
    if orbit2 is not None:
        orbit2 = np.array(orbit2)
        ax.plot(orbit2[:, 0], orbit2[:, 1], orbit2[:, 2], color='green', linestyle='--', label='Orbit 2')

    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.legend()

    if show:
        plt.show()
