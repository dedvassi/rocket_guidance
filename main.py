from physics.thrust.factory import get_thrust_model
from physics.gravity.factory import get_gravity_model
from physics.dynamics import rocket_dynamics
from physics.integrators import rk4_step
from plot.plot_trajectory import plot_trajectory_and_orbits
from utils.orbit_integrator import integrate_orbit, two_body_rhs
from utils.config_loader import ConfigLoader

# импортируем оптимизатор
from optimization.optimizer import TrajectoryOptimizer


# ---- загрузка задачи ----
loader = ConfigLoader("data/config.json")
cfg, rocket, target, state = loader.load()

thrust = get_thrust_model("constant", T_CONST=rocket.Tmax)
gravitation = get_gravity_model("central")
dynamics = rocket_dynamics
integrator = rk4_step

print(f"cfg {cfg}, \n"
      f"rocket {rocket}, \n"
      f"target {target}, \n"
      f"state {state}, \n"
      f"thrust {thrust}, \n"
      f"gravitation {gravitation}, \n"
      f"dynamics {dynamics}, \n"
      f"integrator {integrator}")

t0 = rocket.time["t0"]
tf = rocket.time["tf"]
dt = rocket.time["dt"]

print("Initial mass:", state.mass)
print("t0 =", t0, "tf =", tf, "dt =", dt)


# ---- оптимизация ----
optimizer = TrajectoryOptimizer(
    rocket=rocket,
    thrust_func=thrust,
    gravity_func=gravitation,
    t0=t0,
    tf=tf,
    N=50   # число узлов коллокации
)

res = optimizer.solve(state, target.r_target, target.v_target)

print("Optimization success:", res.success)
print("Message:", res.message)
print("Final objective:", res.fun)

if res.success:
    r_opt, v_opt, m_opt, theta_opt, psi_opt, u_theta_opt, u_psi_opt = optimizer.unpack(res.x)
    print("Final r:", r_opt[-1])
    print("Final v:", v_opt[-1])
    print("Final m:", m_opt[-1])
    print("Final θ:", theta_opt[-1], "Final ψ:", psi_opt[-1])

    # можно сразу нарисовать траекторию
    plot_trajectory_and_orbits(r_opt, target.r_target)


# states = []
# init_orbit = integrate_orbit(state.r, state.v, 2000, 2000, two_body_rhs)
# target_orbit = integrate_orbit(target.r_target, target.v_target, 5000, 5000, two_body_rhs)
# while t <= tf:
#     print(f"t: {t}  r: {state.r} v: {state.v} m: {state.mass} theta: {state.theta} psi: {state.psi}")
#     state = rk4_step(state, dt, dynamics, rocket=rocket, thrust_func=thrust, gravity_func=gravitation)
#     states.append(state)
#     t += dt
#
# plot_trajectory_and_orbits(states, orbit1=init_orbit, orbit2=target_orbit)