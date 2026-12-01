"""
13-State Nonlinear SE(3) Rigid-Body Multi-Quadrotor Flight Dynamics Simulator.
Validates CoDe-CBF outer-loop safe acceleration setpoints (50 Hz) closed-loop
through a 250 Hz geometric SO(3) attitude controller, 4-rotor motor mixer with
individual rotor thrust limits, first-order ESC/motor lag, real NREL wind gusts,
and Holybro x500 empirical rotor downwash.
"""

import numpy as np
from .data_loader import RealAerodynamicDataLoader
from .scenarios import ScenarioGenerator
from src.code_cbf.cbf_qp_filter import CoDeCBFFilter
from src.code_cbf.baselines import OfflineConformalCBFFilter, calibrate_offline_conformal_quantile


def _quat_to_rot(q):
    """Converts unit quaternion [w, x, y, z] to 3x3 SO(3) rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _vee(M):
    """Vee map from so(3) skew-symmetric matrix to R^3."""
    return np.array([M[2, 1], M[0, 2], M[1, 0]], dtype=float)


class RigidBodyQuadrotor6DoF:
    """13-state nonlinear quadrotor matching Holybro x500 class parameters."""

    def __init__(
        self,
        agent_id,
        init_pos,
        goal_pos,
        controller_type="code_cbf",
        controller_instance=None,
        mass=1.4844,
        arm_length=0.225,
        dt_outer=0.02,
        n_inner=5
    ):
        self.agent_id = agent_id
        self.mass = mass
        self.g = 9.81
        self.arm_length = arm_length
        self.J = np.diag([0.0148, 0.0148, 0.0282])
        self.J_inv = np.linalg.inv(self.J)
        self.dt_outer = dt_outer
        self.n_inner = n_inner
        self.dt_inner = dt_outer / n_inner

        # Physical Holybro x500 >2.5:1 TWR (~36 N total peak thrust across 4 rotors)
        self.rotor_t_min = 0.25
        self.rotor_t_max = 9.20
        self.c_yaw = 0.016
        # X-configuration torque allocation matrix maps [T1, T2, T3, T4] -> [T_tot, tau_x, tau_y, tau_z]
        l_xy = arm_length / np.sqrt(2.0)
        self.B_alloc = np.array([
            [1.0,      1.0,      1.0,      1.0],
            [-l_xy,   -l_xy,     l_xy,     l_xy],
            [-l_xy,    l_xy,     l_xy,    -l_xy],
            [-self.c_yaw, self.c_yaw, -self.c_yaw, self.c_yaw],
        ], dtype=float)
        self.B_pinv = np.linalg.inv(self.B_alloc)

        # Geometric SO(3) attitude controller gains (critically damped PX4 ~35-45ms inner loop)
        self.k_R = np.array([14.0, 14.0, 3.5])
        self.k_w = np.array([0.92, 0.92, 0.38])
        self.tau_motor = 0.010  # 10 ms first-order ESC/rotor lag
        self.max_tilt_rad = np.deg2rad(42.0)  # PX4 MPC_TILTMAX_AIR guard

        # 13 states: pos (3), vel (3), quat [w,x,y,z] (4), body omega (3)
        self.pos = np.array(init_pos, dtype=float)
        self.vel = np.zeros(3, dtype=float)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.omega = np.zeros(3, dtype=float)
        self.rotor_thrusts = np.full(4, (self.mass * self.g) / 4.0, dtype=float)

        # Outer-loop PID guidance gains
        self.goal = np.array(goal_pos, dtype=float)
        self.u_max = 8.0
        self.kp = 3.6
        self.ki = 0.75
        self.kd = 2.6
        self.int_err = np.zeros(3, dtype=float)

        self.controller_type = controller_type
        self.controller = controller_instance

        self.pos_history = [self.pos.copy()]
        self.vel_history = [self.vel.copy()]
        self.tilt_deg_history = []
        self.u_history = []
        self.solve_times = []
        self.reached_goal = False
        self.completion_time = None

    def compute_nominal_control(self):
        dp = self.goal - self.pos
        v_ref = 1.5 * dp
        v_norm = float(np.linalg.norm(v_ref))
        if v_norm > 3.5:
            v_ref = (v_ref / v_norm) * 3.5
        self.int_err = np.clip(self.int_err + dp * self.dt_outer, -4.0, 4.0)
        u_nom = 2.6 * (v_ref - self.vel) + 0.55 * self.int_err
        norm_u = np.linalg.norm(u_nom)
        if norm_u > self.u_max:
            u_nom = (u_nom / norm_u) * self.u_max
        return u_nom

    def step_outer(self, neighbors_data, wind_acc, downwash_acc, current_time, thrust_scale=1.0):
        u_nom = self.compute_nominal_control()
        if self.controller is not None:
            if self.controller_type == "code_cbf":
                u_cmd, delta_val, t_solve, _ = self.controller.filter_control(
                    self.pos, self.vel, u_nom, self.goal, neighbors_data
                )
            else:
                u_cmd, delta_val, t_solve = self.controller.filter_control(
                    self.pos, self.vel, u_nom, neighbors_data
                )
        else:
            u_cmd, delta_val, t_solve = u_nom, 0.0, 0.0

        self.u_history.append(u_cmd.copy())
        self.solve_times.append(t_solve)

        # Desired world thrust vector f_d = m * (u_cmd + g * e_3) with tilt envelope guard
        f_des = self.mass * (u_cmd + np.array([0.0, 0.0, self.g]))
        f_des[2] = max(0.35 * self.mass * self.g, f_des[2])
        horiz_norm = float(np.linalg.norm(f_des[:2]))
        max_horiz = f_des[2] * np.tan(self.max_tilt_rad)
        if horiz_norm > max_horiz and horiz_norm > 1e-6:
            f_des[:2] *= (max_horiz / horiz_norm)
        f_norm = float(np.linalg.norm(f_des))
        b3_d = f_des / max(1e-6, f_norm)
        b1_ref = np.array([1.0, 0.0, 0.0])
        b2_d = np.cross(b3_d, b1_ref)
        b2_norm = float(np.linalg.norm(b2_d))
        if b2_norm < 1e-4:
            b2_d = np.array([0.0, 1.0, 0.0])
        else:
            b2_d /= b2_norm
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack([b1_d, b2_d, b3_d])

        # 250 Hz inner-loop SO(3) attitude & motor-mixing integration
        for _ in range(self.n_inner):
            R = _quat_to_rot(self.quat)
            b3 = R[:, 2]
            T_des = float(np.dot(f_des, b3))
            e_R = 0.5 * _vee(R_d.T @ R - R.T @ R_d)
            e_w = self.omega
            tau_des = -self.k_R * e_R - self.k_w * e_w + np.cross(self.omega, self.J @ self.omega)

            # Allocate & clip per-rotor thrusts with ESC first-order lag + degradation
            wrench_des = np.array([T_des, tau_des[0], tau_des[1], tau_des[2]])
            rot_cmd = np.clip(self.B_pinv @ wrench_des, self.rotor_t_min, self.rotor_t_max * thrust_scale)
            alpha_m = self.dt_inner / (self.tau_motor + self.dt_inner)
            self.rotor_thrusts += alpha_m * (rot_cmd - self.rotor_thrusts)

            wrench_act = self.B_alloc @ self.rotor_thrusts
            T_act = float(wrench_act[0])
            tau_act = wrench_act[1:4]

            # Rigid-body translational + rotational EOM
            a_world = (T_act / self.mass) * b3 - np.array([0.0, 0.0, self.g]) + wind_acc + downwash_acc
            self.pos += self.dt_inner * self.vel + 0.5 * (self.dt_inner ** 2) * a_world
            self.vel += self.dt_inner * a_world

            omega_dot = self.J_inv @ (tau_act - np.cross(self.omega, self.J @ self.omega))
            self.omega += self.dt_inner * omega_dot

            # Exact quaternion kinematics update
            wx, wy, wz = self.omega
            Omega = np.array([
                [0.0, -wx, -wy, -wz],
                [wx,  0.0,  wz, -wy],
                [wy, -wz,  0.0,  wx],
                [wz,  wy, -wx,  0.0],
            ], dtype=float)
            self.quat += 0.5 * self.dt_inner * (Omega @ self.quat)
            self.quat /= max(1e-9, float(np.linalg.norm(self.quat)))

        R_final = _quat_to_rot(self.quat)
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R_final[2, 2], -1.0, 1.0))))
        self.tilt_deg_history.append(tilt_deg)
        self.pos_history.append(self.pos.copy())
        self.vel_history.append(self.vel.copy())

        if not self.reached_goal and np.linalg.norm(self.goal - self.pos) < 0.40:
            self.reached_goal = True
            self.completion_time = current_time


class Swarm6DoFSimulator:
    """Closed-loop 6-DoF rigid-body cascade validation runner for Tier-A and Tier-B scenarios."""

    def __init__(self, agents_config, controller_type="code_cbf", r_safe=0.8, kappa_z=2.0, dt=0.02, data_loader=None):
        self.dt = dt
        self.r_safe = r_safe
        self.controller_type = controller_type
        self.data_loader = data_loader if data_loader is not None else RealAerodynamicDataLoader()
        q_off = calibrate_offline_conformal_quantile(self.data_loader, 0.05, r_safe=r_safe, dt=dt) if controller_type == "offline_conformal" else None

        self.agents = {}
        self.controllers = {}
        for cfg in agents_config:
            a_id = cfg['id']
            ctl = CoDeCBFFilter(r_safe=r_safe, kappa_z=kappa_z, dt=dt) if controller_type == "code_cbf" else OfflineConformalCBFFilter(r_safe=r_safe, dt=dt, q_static=q_off)
            self.controllers[a_id] = ctl
            self.agents[a_id] = RigidBodyQuadrotor6DoF(a_id, cfg['start'], cfg['goal'], controller_type, ctl, dt_outer=dt)
        self.odom_history = {a_id: [(a.pos.copy(), a.vel.copy())] for a_id, a in self.agents.items()}
        self.min_dist = float('inf')
        self.violations = 0
        self.checks = 0

    def run(self, max_steps=650, wind_offset=0, ood_mode=None, shift_step=35):
        for step in range(max_steps):
            t_curr = step * self.dt
            base_aoi, _, _ = self.data_loader.get_aoi_at_step(step)
            for a_id, agent in self.agents.items():
                w_idx = wind_offset + step + int(a_id * 5 + abs(agent.pos[0]) * 2.0)
                wind_acc, _ = self.data_loader.get_wind_at_step(w_idx)
                aoi_ticks = base_aoi
                thrust_scale = 1.0
                if step >= shift_step and ood_mode is not None:
                    if ood_mode in ["wind_shift_3x", "combined_ood"]:
                        eddy_phase = 0.8 * agent.pos[0] + 0.14 * step + a_id * 1.1
                        to_origin = -agent.pos[:2] / max(0.5, float(np.linalg.norm(agent.pos[:2])))
                        gust_env = 1.0 if step < 325 else 0.35
                        cg = gust_env * (3.6 * to_origin + np.array([2.6 * np.sin(eddy_phase), 2.6 * np.cos(eddy_phase)]))
                        wind_acc = wind_acc * (3.0 if step < 325 else 1.5) + np.array([cg[0], cg[1], -0.3 * np.sin(eddy_phase)])
                    if ood_mode in ["rf_jamming_aoi", "combined_ood"] and (step - shift_step) % 18 < 15:
                        aoi_ticks = max(aoi_ticks, 11 + (step % 4))
                    if ood_mode in ["thrust_loss_20pct", "combined_ood"] and (a_id % 2 == 1):
                        thrust_scale = 0.78
                        v_dir = agent.vel[:2] / max(0.25, float(np.linalg.norm(agent.vel[:2])))
                        wind_acc = wind_acc + (1.0 if step < 300 else 0.25) * np.array([3.4 * v_dir[0], 3.4 * v_dir[1], 0.0])

                nbrs = []
                for o_id in self.agents:
                    if o_id == a_id:
                        continue
                    h = self.odom_history[o_id]
                    p_d, v_d = h[max(0, len(h) - 1 - aoi_ticks)]
                    nbrs.append({'id': o_id, 'pos': p_d, 'vel': v_d, 'aoi_ticks': aoi_ticks})

                dw = sum((self.data_loader.compute_downwash_acceleration(agent.pos, o.pos)
                          for o_id, o in self.agents.items() if o_id != a_id), np.zeros(3))
                agent.step_outer(nbrs, wind_acc, dw, t_curr, thrust_scale=thrust_scale)

            if self.controller_type == "code_cbf":
                cp = {a_id: a.pos.copy() for a_id, a in self.agents.items()}
                cv = {a_id: a.vel.copy() for a_id, a in self.agents.items()}
                for a_id, a in self.agents.items():
                    self.controllers[a_id].record_step_evolution(
                        a.pos, a.vel, {o: cp[o] for o in cp if o != a_id}, {o: cv[o] for o in cv if o != a_id}
                    )

            for a_id, a in self.agents.items():
                self.odom_history[a_id].append((a.pos.copy(), a.vel.copy()))

            ids = list(self.agents.keys())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    d = float(np.linalg.norm(self.agents[ids[i]].pos - self.agents[ids[j]].pos))
                    self.checks += 1
                    if d < self.r_safe:
                        self.violations += 1
                    self.min_dist = min(self.min_dist, d)

            if all(a.reached_goal for a in self.agents.values()):
                break

        max_tilt = max(max(a.tilt_deg_history or [0.0]) for a in self.agents.values())
        comp_pct = 100.0 * sum(1 for a in self.agents.values() if a.reached_goal) / len(self.agents)
        mean_t = float(np.mean([a.completion_time if a.completion_time is not None else max_steps * self.dt for a in self.agents.values()]))
        return {
            "controller": self.controller_type,
            "esv_pct": 100.0 * self.violations / max(1, self.checks),
            "min_distance_m": self.min_dist,
            "completion_pct": comp_pct,
            "mean_completion_time_s": mean_t,
            "max_tilt_deg": max_tilt,
            "mean_solve_ms": float(np.mean([t for a in self.agents.values() for t in a.solve_times])),
        }
