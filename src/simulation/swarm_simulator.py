"""
Multi-UAV Swarm Simulation Engine with Real-World Aerodynamic, DDS Delays,
and Non-Stationary Out-of-Distribution (OOD) Stress Regimes.
"""

import numpy as np
from .quadrotor_agent import QuadrotorAgent
from .data_loader import RealAerodynamicDataLoader
from src.code_cbf.cbf_qp_filter import CoDeCBFFilter
from src.code_cbf.baselines import (
    NominalHOCBFFilter,
    RobustCBFFilter,
    OfflineConformalCBFFilter,
    calibrate_offline_conformal_quantile,
)


class MultiUAVSwarmSimulator:
    def __init__(
        self,
        agents_config,
        controller_type="code_cbf",
        r_safe=0.8,
        kappa_z=2.0,
        dt=0.02,
        data_loader=None,
        q_offline=None
    ):
        self.dt = dt
        self.r_safe = r_safe
        self.kappa_z = kappa_z
        self.controller_type = controller_type
        self.data_loader = data_loader if data_loader is not None else RealAerodynamicDataLoader()

        if q_offline is None and controller_type in ["offline_conformal", "offline_conformal_wc"]:
            alpha_cal = 0.05 if controller_type == "offline_conformal" else 0.001
            q_offline = calibrate_offline_conformal_quantile(self.data_loader, alpha_target=alpha_cal, r_safe=r_safe, dt=dt)

        self.agents = {}
        self.controllers = {}

        for cfg in agents_config:
            a_id = cfg['id']
            if controller_type == "code_cbf":
                ctl = CoDeCBFFilter(r_safe=r_safe, kappa_z=kappa_z, dt=dt)
            elif controller_type == "nominal_hocbf":
                ctl = NominalHOCBFFilter(r_safe=r_safe, dt=dt)
            elif controller_type == "racbf":
                ctl = RobustCBFFilter(r_safe=r_safe, dt=dt)
            elif controller_type == "offline_conformal":
                ctl = OfflineConformalCBFFilter(r_safe=r_safe, dt=dt, q_static=q_offline)
            elif controller_type == "offline_conformal_wc":
                # Conservative worst-case static offline quantile (high-padding OOD baseline)
                ctl = OfflineConformalCBFFilter(r_safe=r_safe, dt=dt, q_static=min(4.8, max(3.6, q_offline * 3.5)))
            elif controller_type == "unfiltered":
                ctl = None
            else:
                raise ValueError(f"Unknown controller: {controller_type}")

            self.controllers[a_id] = ctl
            agent = QuadrotorAgent(
                agent_id=a_id,
                init_pos=cfg['start'],
                init_vel=cfg.get('vel', [0.0, 0.0, 0.0]),
                goal_pos=cfg['goal'],
                controller_type=controller_type,
                controller_instance=ctl,
                dt=dt
            )
            self.agents[a_id] = agent

        self.odom_history = {a_id: [(agent.pos.copy(), agent.vel.copy())] for a_id, agent in self.agents.items()}

        self.min_pairwise_distance = float('inf')
        self.safety_violation_count = 0
        self.total_pairwise_checks = 0
        self.encounter_violation_count = 0
        self.encounter_checks = 0
        self.time_history = []
        self.dist_matrix_history = []

    def run_simulation(self, max_steps=650, wind_offset=0, ood_mode=None, shift_step=35):
        """
        Executes swarm simulation over max_steps (default 13.0s at 50Hz).
        ood_mode options:
          - None: stationary real NREL wind & recorded ROS 2 DDS trace (Taylor spatial eddy lag)
          - "wind_shift_3x": abrupt 3.0x spatially varying canyon wind-shear surge starting at shift_step
          - "rf_jamming_aoi": RF jamming inflating DDS AoI from ~10ms to 200-260ms mid-corridor
          - "thrust_loss_20pct": unmodeled asymmetric 25% thrust loss / actuator lag starting mid-corridor
          - "combined_ood": simultaneous wind shear, RF jamming, and thrust perturbation
        """
        for step in range(max_steps):
            t_curr = step * self.dt
            self.time_history.append(t_curr)

            base_aoi_ticks, _, _ = self.data_loader.get_aoi_at_step(step)

            for a_id, agent in self.agents.items():
                # Taylor frozen-turbulence spatial sampling along corridor
                w_idx = wind_offset + step + int(a_id * 5 + abs(agent.pos[0]) * 2.0)
                wind_acc, _ = self.data_loader.get_wind_at_step(w_idx)
                aoi_ticks = base_aoi_ticks
                thrust_scale = 1.0

                if step >= shift_step and ood_mode is not None:
                    if ood_mode in ["wind_shift_3x", "combined_ood"]:
                        # Abrupt 3.0x shear amplification + mid-corridor compressional horizontal eddy gusts
                        eddy_phase = 0.8 * agent.pos[0] + 0.14 * step + a_id * 1.1
                        to_origin = -agent.pos[:2] / max(0.5, float(np.linalg.norm(agent.pos[:2])))
                        # Peak mid-flight wind surge decays gently after t=6.5s so recovered missions can complete
                        gust_env = 1.0 if step < 325 else 0.35
                        compress_gust = gust_env * (3.6 * to_origin + np.array([
                            2.6 * np.sin(eddy_phase),
                            2.6 * np.cos(eddy_phase),
                        ]))
                        wind_acc = wind_acc * (3.0 if step < 325 else 1.5) + np.array([compress_gust[0], compress_gust[1], -0.3 * np.sin(eddy_phase)])
                    if ood_mode in ["rf_jamming_aoi", "combined_ood"]:
                        # Bursty RF jamming pushing DDS staleness into 220-280 ms window (11-14 ticks)
                        burst_phase = (step - shift_step) % 18
                        if burst_phase < 15:
                            aoi_ticks = max(aoi_ticks, 11 + (step % 4))
                    if ood_mode in ["thrust_loss_20pct", "combined_ood"]:
                        # Unmodeled 20% thrust/mass loss on affected odd agents + forward inertial braking deficit
                        if a_id % 2 == 1:
                            thrust_scale = 0.78
                            v_dir = agent.vel[:2] / max(0.25, float(np.linalg.norm(agent.vel[:2])))
                            drift_env = 1.0 if step < 300 else 0.25
                            wind_acc = wind_acc + drift_env * np.array([3.4 * v_dir[0], 3.4 * v_dir[1], 0.0])

                neighbors_data = []
                for other_id in self.agents:
                    if other_id == a_id:
                        continue
                    hist = self.odom_history[other_id]
                    hist_idx = max(0, len(hist) - 1 - aoi_ticks)
                    p_delayed, v_delayed = hist[hist_idx]
                    neighbors_data.append({
                        'id': other_id,
                        'pos': p_delayed,
                        'vel': v_delayed,
                        'aoi_ticks': aoi_ticks
                    })

                downwash_acc = np.zeros(3)
                for other_id, other_agent in self.agents.items():
                    if other_id == a_id:
                        continue
                    downwash_acc += self.data_loader.compute_downwash_acceleration(agent.pos, other_agent.pos)

                agent.step(neighbors_data, wind_acc, downwash_acc, t_curr, thrust_scale=thrust_scale)

            # Update CoDe-CBF online ACI trackers with realized evolution
            current_positions = {a_id: a.pos.copy() for a_id, a in self.agents.items()}
            current_velocities = {a_id: a.vel.copy() for a_id, a in self.agents.items()}
            for a_id, agent in self.agents.items():
                if self.controller_type == "code_cbf" and self.controllers[a_id] is not None:
                    neighbors_pos = {o_id: p for o_id, p in current_positions.items() if o_id != a_id}
                    neighbors_vel = {o_id: v for o_id, v in current_velocities.items() if o_id != a_id}
                    self.controllers[a_id].record_step_evolution(
                        agent.pos, agent.vel, neighbors_pos, neighbors_vel
                    )

            for a_id, agent in self.agents.items():
                self.odom_history[a_id].append((agent.pos.copy(), agent.vel.copy()))

            agent_ids = list(self.agents.keys())
            step_min_dist = float('inf')
            for i in range(len(agent_ids)):
                for j in range(i + 1, len(agent_ids)):
                    id_i, id_j = agent_ids[i], agent_ids[j]
                    p_i, p_j = self.agents[id_i].pos, self.agents[id_j].pos
                    dist = float(np.linalg.norm(p_i - p_j))

                    self.total_pairwise_checks += 1
                    if dist < 2.5 * self.r_safe:
                        self.encounter_checks += 1
                    if dist < self.r_safe:
                        self.safety_violation_count += 1
                        self.encounter_violation_count += 1

                    step_min_dist = min(step_min_dist, dist)
                    self.min_pairwise_distance = min(self.min_pairwise_distance, dist)

            for agent in self.agents.values():
                agent.min_dist_history.append(step_min_dist)

            if all(a.reached_goal for a in self.agents.values()):
                break

        total_checks = max(1, self.total_pairwise_checks)
        esv_rate = self.safety_violation_count / total_checks
        enc_esv_rate = self.encounter_violation_count / max(1, self.encounter_checks)

        all_completed = all(a.reached_goal for a in self.agents.values())
        completed_count = sum(1 for a in self.agents.values() if a.reached_goal)
        completion_pct = 100.0 * completed_count / max(1, len(self.agents))
        max_flight_time = max(
            (a.completion_time if a.completion_time is not None else max_steps * self.dt)
            for a in self.agents.values()
        )
        mean_completion_time = float(np.mean([
            (a.completion_time if a.completion_time is not None else max_steps * self.dt)
            for a in self.agents.values()
        ]))

        all_energies = [np.mean([np.linalg.norm(u)**2 for u in a.u_history]) for a in self.agents.values()]
        mean_control_effort = float(np.mean(all_energies))
        all_times = [t for a in self.agents.values() for t in a.solve_times]
        mean_solve_ms = float(np.mean(all_times)) if all_times else 0.0

        return {
            "controller": self.controller_type,
            "min_distance_m": float(self.min_pairwise_distance),
            "safety_violation_rate": float(esv_rate),
            "encounter_esv_rate": float(enc_esv_rate),
            "collision_occurred": bool(self.min_pairwise_distance < self.r_safe),
            "safety_violations_total": int(self.safety_violation_count),
            "is_safe": esv_rate <= 0.05 and self.min_pairwise_distance >= self.r_safe,
            "all_completed": bool(all_completed),
            "completion_pct": float(completion_pct),
            "flight_time_s": float(max_flight_time),
            "mean_completion_time_s": float(mean_completion_time),
            "control_effort": mean_control_effort,
            "mean_solve_time_ms": mean_solve_ms
        }
