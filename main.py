import numpy as np

from physics.thrust.factory import get_thrust_model
from physics.gravity.factory import get_gravity_model
from physics.dynamics import rocket_dynamics
from physics.integrators import rk4_step
from models.orbit import StateVector, OrbitTarget
from plot.plot_trajectory import plot_trajectory_and_orbits
from utils.orbit_integrator import integrate_orbit, two_body_rhs
from utils.config_loader import ConfigLoader

# импортируем оптимизатор
from optimization.optimizer import TrajectoryOptimizer


# ---- загрузка задачи ----
loader = ConfigLoader("data/config.json")
cfg, rocket, target, state0 = loader.load()

thrust = get_thrust_model("constant", T_CONST=rocket.Tmax)
gravitation = get_gravity_model("central")
dynamics = rocket_dynamics
integrator = rk4_step

print(f"cfg {cfg}, \n"
      f"rocket {rocket}, \n"
      f"target {target}, \n"
      f"state {state0}, \n"
      f"thrust {thrust}, \n"
      f"gravitation {gravitation}, \n"
      f"dynamics {dynamics}, \n"
      f"integrator {integrator}")

t0 = rocket.time["t0"]
tf = rocket.time["tf"]
dt = rocket.time["dt"]

print("Initial mass:", state0.mass)
print("t0 =", t0, "tf =", tf, "dt =", dt)


# # ---- оптимизация ----
# optimizer = TrajectoryOptimizer(
#     rocket=rocket,
#     thrust_func=thrust,
#     gravity_func=gravitation,
#     t0=t0,
#     tf=tf,
#     N=20   # число узлов коллокации
# )
#
# res = optimizer.solve(state, target.r_target, target.v_target)
#
# print("Optimization success:", res.success)
# print("Message:", res.message)
# print("Final objective:", res.fun)
#
# if res.success:
#     r_opt, v_opt, m_opt, theta_opt, psi_opt, u_theta_opt, u_psi_opt = optimizer.unpack(res.x)
#     print("Final r:", r_opt[-1])
#     print("Final v:", v_opt[-1])
#     print("Final m:", m_opt[-1])
#     print("Final θ:", theta_opt[-1], "Final ψ:", psi_opt[-1])
#
#     # можно сразу нарисовать траекторию
#     # plot_trajectory_and_orbits(r_opt, target.r_target)

# невязка по координате скорости
# def discrepancy(state: StateVector, target=target):
#     return np.sum(((state.r / 6371000) - (target.r_target / 6371000))**2) + np.sum(((state.v / 8000) - (target.v_target / 8000))**2)
MU = 3.986e14  # гравитационный параметр Земли [м^3/с^2]

def orbital_invariants(state: StateVector):
    r = state.r
    v = state.v
    r_norm = np.linalg.norm(r)
    v_norm = np.linalg.norm(v)
    energy = 0.5 * v_norm**2 - MU / r_norm   # удельная энергия
    h = np.cross(r, v)                       # момент импульса
    return energy, h

def discrepancy(state: StateVector, target=target):
    energy, h = orbital_invariants(state)
    energy_t, h_t = orbital_invariants(target)

    # невязка: разница энергий + разница векторов импульса
    err_energy = (energy - energy_t)**2 / abs(energy_t)**2
    err_h = np.sum((h - h_t)**2) / np.sum(h_t**2)

    return err_energy + err_h

t = t0
states = []
init_orbit = integrate_orbit(state0.r, state0.v, 2000, 2000, two_body_rhs)
target_orbit = integrate_orbit(target.r, target.v, 5000, 5000, two_body_rhs)
# диапазон управления u_theta
u_theta_values = np.arange(-1.0, 1.01, 0.01)
# диапазон управления u_psi
u_psi_values = np.arange(-1.0, 1.01, 0.01)

state = state0
err = discrepancy(state)
while True:
    # словари для хранения ошибок
    discrepancy_theta = {}
    discrepancy_psi = {}
    # for u in u_theta_values:
    #     state_next = rk4_step(state, dt, dynamics,
    #                           rocket=rocket,
    #                           thrust_func=thrust,
    #                           gravity_func=gravitation,
    #                           u_theta=u, u_psi=0.0)
    #     discrepancy_theta[u] = discrepancy(state_next)
    #
    # # стреляем вариантами u_psi (при u_theta=0)
    # for u in u_psi_values:
    #     state_next = rk4_step(state, dt, dynamics,
    #                           rocket=rocket,
    #                           thrust_func=thrust,
    #                           gravity_func=gravitation,
    #                           u_theta=0.0, u_psi=u)
    #     discrepancy_psi[u] = discrepancy(state_next)
    #
    # best_u_theta = min(discrepancy_theta, key=discrepancy_theta.get)
    # best_u_psi = min(discrepancy_psi, key=discrepancy_psi.get)
    #
    # state = rk4_step(state, dt, dynamics,
    #                  rocket=rocket,
    #                  thrust_func=thrust,
    #                  gravity_func=gravitation,
    #                  u_theta=best_u_theta,
    #                  u_psi=best_u_psi)
    results = {}
    for u_theta in u_theta_values:
        for u_psi in u_psi_values:
            state_next = rk4_step(
                state,
                dt,
                dynamics,
                rocket=rocket,
                thrust_func=thrust,
                gravity_func=gravitation,
                u_theta=u_theta,
                u_psi=u_psi
            )

            results[(u_theta, u_psi)] = discrepancy(state_next)
    best_pair = min(results, key=results.get)
    state = rk4_step(
        state,
        dt,
        dynamics,
        rocket=rocket,
        thrust_func=thrust,
        gravity_func=gravitation,
        u_theta=best_pair[0],
        u_psi=best_pair[1]
    )
    states.append(state)
    t += dt
    print(f"t: {t} err: {discrepancy(state)} r: {state.r} v: {state.v} m: {state.mass} theta: {state.theta} psi: {state.psi}")
    if discrepancy(state) >= err:
        break
    else:
        err = discrepancy(state)
    if state.mass <= rocket.mass_dry:
        break

    t += dt

plot_trajectory_and_orbits(states, orbit1=init_orbit, orbit2=target_orbit)