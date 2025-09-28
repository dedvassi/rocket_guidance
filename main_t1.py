#!/usr/bin/env python3
# rocket_guidance_collocation_improved.py
# Direct collocation (trapezoidal) with theta,psi as states and u1,u2 as controls.
# After optimization integrates trajectory with RK4 and plots 3D orbits & transfer.

import numpy as np
from scipy.optimize import minimize
import math
import time
import matplotlib.pyplot as plt

# -----------------------------
# USER PARAMETERS (updated)
# -----------------------------
mu = 3.986004418e14    # Earth's gravitational parameter [m^3/s^2]
g0 = 9.80665           # m/s^2
Isp = 359.0            # s
T_const = 294.3e3      # N
m0 = 66500.0           # kg initial mass
m_dry = 6500.0         # kg dry mass (engine cutoff)
mdot = T_const / (Isp * g0)  # kg/s

# angular rate limits (controls)
u1_max_rad = math.radians(1.0)   # rad/s (dtheta/dt max)
u2_max_rad = math.radians(1.0)   # rad/s (dpsi/dt max)

# time horizon
tf = 251.65  # s

# initial / target states (from your original file)
r0 = np.array([-1.015882199473744e6, 6.483542469240225e6, 9.325506483892039e4])
v0 = np.array([4.392780476072950e3, 1.063151825507899e3, -4.683882557219124e2])
r_target = np.array([0.0, 8.298992812898258e6, 0.0])
v_target = np.array([6.594183702580077e3, -7.845063117368272e2, 0.0])

# initial orientation (given)
theta_initial = math.radians(20.37)  # rad
psi_initial = math.radians(8.31)     # rad

# collocation nodes
N = 10  # default — increase (e.g., 30..50) for better accuracy but costs more CPU
t_nodes = np.linspace(0.0, tf, N)

# -----------------------------
# Utilities: pack/unpack variables
# States per node: r (3), v (3), m (1), theta (1), psi (1) -> 9 per node
# Controls per node: u1 (dtheta/dt), u2 (dpsi/dt) -> 2 per node
# Total optimization vars = 11*N
# -----------------------------
def unpack_vars(x):
    states = x[:9 * N].copy()
    controls = x[9 * N:].copy()
    return states, controls

def pack_vars(states, controls):
    r = states[0:3 * N].reshape((N, 3))
    v = states[3 * N:6 * N].reshape((N, 3))
    m = states[6 * N:7 * N]
    theta = states[7 * N:8 * N]
    psi = states[8 * N:9 * N]
    u1 = controls[0:N]
    u2 = controls[N:2 * N]
    return r, v, m, theta, psi, u1, u2

# -----------------------------
# Dynamics residuals: trapezoidal collocation
# For each interval i -> i+1 create residuals:
# r_res: (r_{i+1} - r_i)/dt - 0.5*(v_i + v_{i+1}) = 0
# v_res: (v_{i+1} - v_i)/dt - 0.5*(a_i + a_{i+1}) = 0
# m_res: (m_{i+1} - m_i)/dt - 0.5*(dm_i + dm_{i+1}) = 0
# theta_res: (theta_{i+1} - theta_i)/dt - 0.5*(u1_i + u1_{i+1}) = 0
# psi_res: (psi_{i+1} - psi_i)/dt - 0.5*(u2_i + u2_{i+1}) = 0
# -----------------------------
def dynamics_residual(x):
    states, controls = unpack_vars(x)
    r, v, m, theta, psi, u1, u2 = pack_vars(states, controls)
    res = np.zeros(9 * (N - 1))
    for i in range(N - 1):
        dt = t_nodes[i + 1] - t_nodes[i]
        # position residual
        res[9 * i:9 * i + 3] = (r[i + 1] - r[i]) / dt - 0.5 * (v[i] + v[i + 1])
        # accelerations
        rnorm_i = np.linalg.norm(r[i])
        a_grav_i = -mu * r[i] / rnorm_i ** 3 if rnorm_i > 0 else np.zeros(3)
        uvec_i = np.array([math.sin(theta[i]) * math.cos(psi[i]),
                           math.sin(theta[i]) * math.sin(psi[i]),
                           math.cos(theta[i])])
        a_thrust_i = (T_const / m[i]) * uvec_i if m[i] > m_dry else np.zeros(3)
        a_i = a_grav_i + a_thrust_i

        rnorm_next = np.linalg.norm(r[i + 1])
        a_grav_next = -mu * r[i + 1] / rnorm_next ** 3 if rnorm_next > 0 else np.zeros(3)
        uvec_next = np.array([math.sin(theta[i + 1]) * math.cos(psi[i + 1]),
                              math.sin(theta[i + 1]) * math.sin(psi[i + 1]),
                              math.cos(theta[i + 1])])
        a_thrust_next = (T_const / m[i + 1]) * uvec_next if m[i + 1] > m_dry else np.zeros(3)
        a_next = a_grav_next + a_thrust_next

        res[9 * i + 3:9 * i + 6] = (v[i + 1] - v[i]) / dt - 0.5 * (a_i + a_next)
        # mass residual
        dm_dt_i = -mdot if m[i] > m_dry else 0.0
        dm_dt_next = -mdot if m[i + 1] > m_dry else 0.0
        res[9 * i + 6] = (m[i + 1] - m[i]) / dt - 0.5 * (dm_dt_i + dm_dt_next)
        # theta, psi residuals
        res[9 * i + 7] = (theta[i + 1] - theta[i]) / dt - 0.5 * (u1[i] + u1[i + 1])
        res[9 * i + 8] = (psi[i + 1] - psi[i]) / dt - 0.5 * (u2[i] + u2[i + 1])
    return res

# -----------------------------
# Constraints: equality (dynamics + init + terminal)
# -----------------------------
def constraints_eq(x):
    states, controls = unpack_vars(x)
    r, v, m, theta, psi, u1, u2 = pack_vars(states, controls)
    dyn = dynamics_residual(x)
    eq_init = np.hstack([r[0] - r0,
                         v[0] - v0,
                         np.array([m[0] - m0]),
                         np.array([theta[0] - theta_initial]),
                         np.array([psi[0] - psi_initial])])
    eq_term = np.hstack([r[-1] - r_target, v[-1] - v_target])
    return np.hstack([dyn, eq_init, eq_term])

# -----------------------------
# Objective
# J = ||r(tf)-r_target||^2 + (tf^2)*||v(tf)-v_target||^2 + small reg on u
# -----------------------------
def objective(x):
    states, controls = unpack_vars(x)
    r, v, m, theta, psi, u1, u2 = pack_vars(states, controls)
    r_tf = r[-1]
    v_tf = v[-1]
    J = np.sum((r_tf - r_target) ** 2) + (tf ** 2) * np.sum((v_tf - v_target) ** 2)
    J += 1e-3 * (np.sum(u1 ** 2) + np.sum(u2 ** 2))  # small control regularizer
    return J

# -----------------------------
# Initial guess
# -----------------------------
m_final_est = max(m_dry, m0 - mdot * tf)
r_guess = np.linspace(r0, r_target, N)
v_guess = np.linspace(v0, v_target, N)
m_guess = np.linspace(m0, m_final_est, N)
theta_guess = np.full(N, theta_initial)
psi_guess = np.full(N, psi_initial)
u1_guess = np.zeros(N)
u2_guess = np.zeros(N)

states_guess = np.hstack([r_guess.flatten(), v_guess.flatten(), m_guess, theta_guess, psi_guess])
controls_guess = np.hstack([u1_guess, u2_guess])
x0 = np.hstack([states_guess, controls_guess])

# -----------------------------
# Bounds
# -----------------------------
total_vars = 11 * N
lb = np.full(total_vars, -np.inf)
ub = np.full(total_vars, np.inf)

# mass bounds
lb[6 * N:7 * N] = m_dry
ub[6 * N:7 * N] = m0 * 1.05

# theta bounds [0, pi]
lb[7 * N:8 * N] = 0.0
ub[7 * N:8 * N] = np.pi

# psi bounds [-pi, pi]
lb[8 * N:9 * N] = -np.pi
ub[8 * N:9 * N] = np.pi

# controls bounds (u1,u2)
lb[9 * N:10 * N] = -u1_max_rad
ub[9 * N:10 * N] = u1_max_rad
lb[10 * N:11 * N] = -u2_max_rad
ub[10 * N:11 * N] = u2_max_rad

bounds = [(lb[i], ub[i]) for i in range(total_vars)]

# constraints list for minimize
cons = [{'type': 'eq', 'fun': constraints_eq}]

# -----------------------------
# Solve NLP
# -----------------------------
print(f"Starting optimization, N={N}, vars={total_vars}, mdot={mdot:.3f} kg/s")
t0 = time.time()
res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons,
               options={'maxiter': 200, 'ftol': 1e-7, 'disp': True})
t_elapsed = time.time() - t0
print(f"Optimization finished in {t_elapsed:.1f}s, success={res.success}, message={res.message}, fun={res.fun if res.success else 'n/a'}")

if res.success:
    x_opt = res.x
else:
    print("Warning: optimizer did not converge; falling back to initial guess for trajectory integration.")
    x_opt = x0

states_opt, controls_opt = unpack_vars(x_opt)
r_nodes, v_nodes, m_nodes, theta_nodes, psi_nodes, u1_nodes, u2_nodes = pack_vars(states_opt, controls_opt)

# -----------------------------
# RK4 integration of continuous dynamics using u1,u2 (interpolated)
# state y = [r(3), v(3), m, theta, psi]
# -----------------------------
def make_interpolant(t_nodes, values):
    def f(t):
        if t <= t_nodes[0]:
            return values[0]
        if t >= t_nodes[-1]:
            return values[-1]
        return np.interp(t, t_nodes, values)
    return f

u1_fun = make_interpolant(t_nodes, u1_nodes)
u2_fun = make_interpolant(t_nodes, u2_nodes)

def rhs(y, t):
    r = y[0:3]; v = y[3:6]; m = y[6]; theta = y[7]; psi = y[8]
    rnorm = np.linalg.norm(r)
    a_grav = -mu * r / rnorm**3 if rnorm>0 else np.zeros(3)
    uvec = np.array([math.sin(theta) * math.cos(psi),
                     math.sin(theta) * math.sin(psi),
                     math.cos(theta)])
    a_thrust = (T_const / m) * uvec if m > m_dry else np.zeros(3)
    dm_dt = -mdot if m > m_dry else 0.0
    u1 = u1_fun(t)
    u2 = u2_fun(t)
    dydt = np.zeros(9)
    dydt[0:3] = v
    dydt[3:6] = a_grav + a_thrust
    dydt[6] = dm_dt
    dydt[7] = u1
    dydt[8] = u2
    return dydt

# integrate with RK4
N_dense = 600
t_dense = np.linspace(0.0, tf, N_dense)
y = np.zeros(9); y[0:3] = r0; y[3:6] = v0; y[6] = m0; y[7] = theta_initial; y[8] = psi_initial
traj = np.zeros((N_dense, 9))
traj[0,:] = y.copy()
for k in range(1, N_dense):
    t_prev = t_dense[k-1]
    dt = t_dense[k] - t_prev
    k1 = rhs(y, t_prev)
    k2 = rhs(y + 0.5*dt*k1, t_prev + 0.5*dt)
    k3 = rhs(y + 0.5*dt*k2, t_prev + 0.5*dt)
    k4 = rhs(y + dt*k3, t_prev + dt)
    y = y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    traj[k,:] = y.copy()

r_traj = traj[:,0:3]
v_traj = traj[:,3:6]
m_traj = traj[:,6]
theta_traj = traj[:,7]
psi_traj = traj[:,8]

# -----------------------------
# For visualization: propagate two-body orbits for initial and target states
# -----------------------------
def integrate_twobody(r_init, v_init, t_span, K):
    tspan = np.linspace(0.0, t_span, K)
    y = np.zeros((K,6))
    y[0,0:3] = r_init.copy()
    y[0,3:6] = v_init.copy()
    for i in range(1,K):
        dt = tspan[i] - tspan[i-1]
        r = y[i-1,0:3]; v = y[i-1,3:6]
        rnorm = np.linalg.norm(r)
        a = -mu * r / rnorm**3 if rnorm>0 else np.zeros(3)
        k1r = v; k1v = a
        r2 = r + 0.5*dt*k1r; v2 = v + 0.5*dt*k1v
        rnorm2 = np.linalg.norm(r2)
        k2r = v2; k2v = -mu * r2 / rnorm2**3 if rnorm2>0 else np.zeros(3)
        r3 = r + 0.5*dt*k2r; v3 = v + 0.5*dt*k2v
        rnorm3 = np.linalg.norm(r3)
        k3r = v3; k3v = -mu * r3 / rnorm3**3 if rnorm3>0 else np.zeros(3)
        r4 = r + dt*k3r; v4 = v + dt*k3v
        rnorm4 = np.linalg.norm(r4)
        k4r = v4; k4v = -mu * r4 / rnorm4**3 if rnorm4>0 else np.zeros(3)
        y[i,0:3] = r + (dt/6.0)*(k1r + 2*k2r + 2*k3r + k4r)
        y[i,3:6] = v + (dt/6.0)*(k1v + 2*k2v + 2*k3v + k4v)
    return tspan, y

def orbital_period(r_vec, v_vec):
    r = np.linalg.norm(r_vec); v = np.linalg.norm(v_vec)
    eps = v**2/2 - mu/r
    if eps < 0:
        a = -mu/(2*eps)
        return 2*math.pi*math.sqrt(a**3/mu)
    else:
        return None

T0 = orbital_period(r0, v0)
Tt = orbital_period(r_target, v_target)
span0 = T0 if T0 is not None else tf*3.0
spant = Tt if Tt is not None else tf*3.0
t0_orb, y0_orb = integrate_twobody(r0, v0, span0, 600)
tt_orb, yt_orb = integrate_twobody(r_target, v_target, spant, 600)

# -----------------------------
# Plotting 3D: Earth, two orbits, transfer trajectory
# -----------------------------
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

# Earth wireframe
# R_earth = 6371000.0
# u = np.linspace(0, 2*np.pi, 30)
# v_s = np.linspace(0, np.pi, 15)
# xs = R_earth * np.outer(np.cos(u), np.sin(v_s))
# ys = R_earth * np.outer(np.sin(u), np.sin(v_s))
# zs = R_earth * np.outer(np.ones_like(u), np.cos(v_s))
# ax.plot_wireframe(xs, ys, zs, linewidth=0.3, alpha=0.3)

# orbits & transfer
ax.plot(y0_orb[:,0], y0_orb[:,1], y0_orb[:,2], label='Initial orbit (r0,v0)')
ax.plot(yt_orb[:,0], yt_orb[:,1], yt_orb[:,2], label='Target orbit (r_target,v_target)')
ax.plot(r_traj[:,0], r_traj[:,1], r_traj[:,2], label='Transfer trajectory', linewidth=2)

# markers
ax.scatter(r0[0], r0[1], r0[2], s=40); ax.text(r0[0], r0[1], r0[2], 'start')
ax.scatter(r_target[0], r_target[1], r_target[2], s=40); ax.text(r_target[0], r_target[1], r_target[2], 'target')
ax.scatter(r_traj[-1,0], r_traj[-1,1], r_traj[-1,2], marker='x', s=50); ax.text(r_traj[-1,0], r_traj[-1,1], r_traj[-1,2], 'transfer end')

ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
ax.set_title('Transfer trajectory + initial/target orbits')
ax.legend()

# equal axes
all_x = y0_orb[:,0]; all_y = y0_orb[:,1]; all_z = y0_orb[:,2]
max_range = np.array([all_x.max()-all_x.min(), all_y.max()-all_y.min(), all_z.max()-all_z.min()]).max()/2.0
mid_x = (all_x.max()+all_x.min())*0.5
mid_y = (all_y.max()+all_y.min())*0.5
mid_z = (all_z.max()+all_z.min())*0.5
ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, mid_y + max_range)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

plt.tight_layout()
plt.savefig('transfer_trajectory.png', dpi=200)
plt.show()
print("Saved figure transfer_trajectory.png")

# Save numerical results for review
np.savez('optimized_solution.npz',
         t_nodes=t_nodes,
         r_nodes=r_nodes, v_nodes=v_nodes, m_nodes=m_nodes,
         theta_nodes=theta_nodes, psi_nodes=psi_nodes,
         u1_nodes=u1_nodes, u2_nodes=u2_nodes,
         t_dense=t_dense, r_traj=r_traj, v_traj=v_traj, m_traj=m_traj)
print("Saved optimized_solution.npz")

# -----------------------------
# Print summary: nodes vs integrated trajectory
# -----------------------------
print("\nSummary at final node (collocation nodes):")
print("r(tf) node:", r_nodes[-1])
print("Delta r (node):", r_nodes[-1] - r_target)
print("||Delta r|| node [km]:", np.linalg.norm(r_nodes[-1] - r_target)/1000)
print("v(tf) node:", v_nodes[-1])
print("Delta v (node):", v_nodes[-1] - v_target)
print("||Delta v|| node [m/s]:", np.linalg.norm(v_nodes[-1] - v_target))
print("m(tf) node:", m_nodes[-1])

print("\nSummary at final state (after RK4 integration):")
r_end = r_traj[-1]
v_end = v_traj[-1]
m_end = m_traj[-1]
print("r(tf) integrated:", r_end)
print("Delta r (integrated):", r_end - r_target)
print("||Delta r|| integrated [km]:", np.linalg.norm(r_end - r_target)/1000)
print("v(tf) integrated:", v_end)
print("Delta v (integrated):", v_end - v_target)
print("||Delta v|| integrated [m/s]:", np.linalg.norm(v_end - v_target))
print("m(tf) integrated:", m_end)

