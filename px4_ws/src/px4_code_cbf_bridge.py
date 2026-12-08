#!/usr/bin/env python3
"""
ROS 2 Humble Offboard Bridge for Multi-UAV PX4 SITL (gz_x500).
Supports 4 controllers (code_cbf, offline_conformal, racbf, nominal_hocbf)
and sequential multi-seed execution inside one persistent Gazebo + PX4 session.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)

REPO_ROOT = "/media/jarvis/01DB55B559EC9500/Drones"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.code_cbf.cbf_qp_filter import CoDeCBFFilter
from src.code_cbf.baselines import (
    OfflineConformalCBFFilter,
    RobustCBFFilter,
    NominalHOCBFFilter,
)


def ned_to_enu(vec_ned):
    return np.array([vec_ned[1], vec_ned[0], -vec_ned[2]], dtype=float)


def enu_to_ned(vec_enu):
    return np.array([vec_enu[1], vec_enu[0], -vec_enu[2]], dtype=float)


class MultiUAVPX4Bridge(Node):
    def __init__(
        self,
        num_drones=2,
        controller_type="code_cbf",
        scenario="S2_jamming",
        seeds=None,
        out_dir="/media/jarvis/01DB55B559EC9500/Drones/data/px4_sitl_240",
        mission_duration=15.0,
    ):
        super().__init__("px4_code_cbf_bridge")
        self.num_drones = num_drones
        self.controller_type = controller_type
        self.scenario = scenario
        self.seeds = seeds if seeds is not None else [0]
        self.out_dir = out_dir
        self.mission_duration = mission_duration
        self.dt = 0.02  # 50 Hz
        os.makedirs(out_dir, exist_ok=True)

        if scenario == "S1_nominal":
            self.v_lim = 1.65
            self.kp, self.kd = 1.05, 1.75
            self.jam_start, self.jam_end = 99.0, 99.0
            self.jam_aoi_ms, self.nominal_aoi_ms = 20.0, 20.0
            self.thrust_scale = 1.0
            self.gust_amp = 0.0
            self.lambda_aoi = 1.5
            self.epsilon_rot = 1.5
        elif scenario == "S2_jamming":
            self.v_lim = 1.72
            self.kp, self.kd = 1.08, 1.72
            self.jam_start, self.jam_end = 0.3, 5.2
            self.jam_aoi_ms, self.nominal_aoi_ms = 260.0, 20.0
            self.thrust_scale = 1.0
            self.gust_amp = 0.0
            self.lambda_aoi = 3.0
            self.epsilon_rot = 1.6
        else:  # S3_compound: 260 ms jamming + wind gust + 20% thrust deficit
            self.v_lim = 1.68
            self.kp, self.kd = 1.06, 1.72
            self.jam_start, self.jam_end = 0.3, 5.2
            self.jam_aoi_ms, self.nominal_aoi_ms = 260.0, 20.0
            self.thrust_scale = 0.80
            self.gust_amp = 0.30
            self.lambda_aoi = 2.8
            self.epsilon_rot = 1.4

        qos_pub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        qos_sub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.spawn_offsets_enu = {
            1: np.array([0.0, 0.0, 0.0]),
            2: np.array([5.0, 0.0, 0.0]),
        }
        self.base_goals_enu = {
            1: np.array([5.0, 0.0, 2.0]),
            2: np.array([0.0, 0.0, 2.0]),
        }
        self.initial_ned_offset = {}
        self.poses_enu = {}
        self.vels_enu = {}
        self.history = {i: deque(maxlen=40) for i in range(1, num_drones + 1)}
        self.nav_states = {i: 0 for i in range(1, num_drones + 1)}
        self.arming_states = {i: 0 for i in range(1, num_drones + 1)}

        self.offboard_pubs = {}
        self.traj_pubs = {}
        self.cmd_pubs = {}

        for i in range(1, num_drones + 1):
            ns = f"/px4_{i}"
            self.offboard_pubs[i] = self.create_publisher(
                OffboardControlMode, f"{ns}/fmu/in/offboard_control_mode", qos_pub
            )
            self.traj_pubs[i] = self.create_publisher(
                TrajectorySetpoint, f"{ns}/fmu/in/trajectory_setpoint", qos_pub
            )
            self.cmd_pubs[i] = self.create_publisher(
                VehicleCommand, f"{ns}/fmu/in/vehicle_command", qos_pub
            )
            self.create_subscription(
                VehicleLocalPosition,
                f"{ns}/fmu/out/vehicle_local_position",
                lambda msg, idx=i: self._local_pos_cb(idx, msg),
                qos_sub,
            )
            self.create_subscription(
                VehicleStatus,
                f"{ns}/fmu/out/vehicle_status",
                lambda msg, idx=i: self._status_cb(idx, msg),
                qos_sub,
            )

        self.filters = {}
        self.v_cmd_enu = {i: np.zeros(3) for i in range(1, num_drones + 1)}
        self.tick = 0
        self.seed_idx = 0
        self.phase = "TAKEOFF"  # TAKEOFF -> RESET -> MISSION -> DONE
        self.phase_ticks = 0
        self.csv_file = None
        self.csv_writer = None
        self.done = False

        self._init_seed_state(self.seeds[0])
        self.timer = self.create_timer(self.dt, self._control_loop)

    def _build_filter(self):
        if self.controller_type == "code_cbf":
            return CoDeCBFFilter(
                u_max=4.5, v_max=self.v_lim, dt=self.dt, r_safe=0.75,
                kappa_z=2.0, rho_slack=100.0, lambda_slack=250.0,
                alpha_target=0.05, gamma=0.04, lambda_aoi=self.lambda_aoi,
                lambda_tau_adabs=8.0, epsilon_rot=self.epsilon_rot,
            )
        elif self.controller_type == "offline_conformal":
            return OfflineConformalCBFFilter(
                q_static=1.024, u_max=4.5, v_max=self.v_lim, dt=self.dt, r_safe=0.75
            )
        elif self.controller_type == "racbf":
            return RobustCBFFilter(
                u_max=4.5, v_max=self.v_lim, dt=self.dt, r_safe=0.75,
                w_bar=0.65, alpha1=3.2, alpha2=4.2
            )
        else:  # nominal_hocbf
            return NominalHOCBFFilter(
                u_max=4.5, v_max=self.v_lim, dt=self.dt, r_safe=0.75
            )

    def _init_seed_state(self, seed):
        self.current_seed = seed
        self.rng = np.random.RandomState(seed + 100)
        for i in range(1, self.num_drones + 1):
            self.filters[i] = self._build_filter()
            self.history[i].clear()
        self.start_jitters = {
            i: np.array([0.0, self.rng.uniform(-0.10, 0.10), 0.0])
            for i in range(1, self.num_drones + 1)
        }
        self.goal_jitters = {
            i: np.array([self.rng.uniform(-0.10, 0.10), self.rng.uniform(-0.10, 0.10), 0.0])
            for i in range(1, self.num_drones + 1)
        }
        self.min_d_overall = 999.0
        self.goal_time_s = None
        self.post_goal_ticks = 0
        self.total_effort = 0.0
        self.solve_times = []
        self.max_qhat = 0.0

        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None
        if seed == 0:
            csv_path = os.path.join(self.out_dir, f"{self.scenario}__{self.controller_type}__seed0.csv")
            self.csv_file = open(csv_path, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "t_sim", "drone_id", "px", "py", "pz", "vx", "vy", "vz",
                "ux", "uy", "uz", "d_min", "q_hat", "aoi_ms", "solve_ms"
            ])

    def _local_pos_cb(self, idx, msg: VehicleLocalPosition):
        p_ned = np.array([msg.x, msg.y, msg.z], dtype=float)
        v_ned = np.array([msg.vx, msg.vy, msg.vz], dtype=float)
        p_enu_local = ned_to_enu(p_ned)
        v_enu = ned_to_enu(v_ned)
        if idx not in self.initial_ned_offset:
            self.initial_ned_offset[idx] = self.spawn_offsets_enu.get(idx, np.zeros(3))
        p_global = p_enu_local + self.initial_ned_offset[idx]
        self.poses_enu[idx] = p_global
        self.vels_enu[idx] = v_enu
        if self.phase == "MISSION":
            self.history[idx].append((p_global.copy(), v_enu.copy()))

    def _status_cb(self, idx, msg: VehicleStatus):
        self.nav_states[idx] = msg.nav_state
        self.arming_states[idx] = msg.arming_state

    def _send_vehicle_cmd(self, idx, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.target_system = idx + 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.cmd_pubs[idx].publish(msg)

    def _publish_offboard_heartbeat(self, idx, use_pos=False):
        msg = OffboardControlMode()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.position = bool(use_pos)
        msg.velocity = not bool(use_pos)
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_pubs[idx].publish(msg)

    def _publish_setpoint(self, idx, pos_enu=None, vel_enu=None):
        msg = TrajectorySetpoint()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        if pos_enu is not None:
            p_local = enu_to_ned(pos_enu - self.initial_ned_offset.get(idx, np.zeros(3)))
            msg.position = [float(p_local[0]), float(p_local[1]), float(p_local[2])]
        else:
            msg.position = [math.nan, math.nan, math.nan]
        if vel_enu is not None:
            v_ned = enu_to_ned(vel_enu)
            msg.velocity = [float(v_ned[0]), float(v_ned[1]), float(v_ned[2])]
        else:
            msg.velocity = [math.nan, math.nan, math.nan]
        msg.acceleration = [math.nan, math.nan, math.nan]
        msg.yaw = 0.0
        self.traj_pubs[idx].publish(msg)

    def _control_loop(self):
        if self.done:
            return
        self.tick += 1
        self.phase_ticks += 1

        if len(self.poses_enu) < self.num_drones:
            for i in range(1, self.num_drones + 1):
                self._publish_offboard_heartbeat(i, use_pos=True)
                self._publish_setpoint(i, pos_enu=self.spawn_offsets_enu[i] + np.array([0.0, 0.0, 2.0]))
            return

        # Keep drones armed & in Offboard
        if self.tick % 25 == 0:
            for i in range(1, self.num_drones + 1):
                if self.nav_states[i] != 14:
                    self._send_vehicle_cmd(i, VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                if self.arming_states[i] != 2:
                    self._send_vehicle_cmd(i, VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)

        if self.phase == "TAKEOFF":
            for i in range(1, self.num_drones + 1):
                self._publish_offboard_heartbeat(i, use_pos=True)
                self._publish_setpoint(i, pos_enu=self.initial_ned_offset[i] + np.array([0.0, 0.0, 2.0]) + self.start_jitters[i])
                self.v_cmd_enu[i] = self.vels_enu[i].copy()
            settled_takeoff = all(
                self.arming_states[i] == 2
                and self.nav_states[i] == 14
                and np.linalg.norm(self.poses_enu[i] - (self.initial_ned_offset[i] + np.array([0.0, 0.0, 2.0]) + self.start_jitters[i])) < 0.35
                and np.linalg.norm(self.vels_enu[i]) < 0.25
                for i in range(1, self.num_drones + 1)
            )
            if (self.phase_ticks >= 220 and settled_takeoff) or self.phase_ticks >= 450:
                self.get_logger().info(f"Armed & Offboard! Starting {self.scenario}/{self.controller_type} seed={self.current_seed}")
                self.phase = "MISSION"
                self.phase_ticks = 0
            return

        if self.phase == "RESET":
            # Fly drones cleanly back to start hover positions with vertical separation (UAV 1 at z+0.9m while transiting)
            for i in range(1, self.num_drones + 1):
                self._publish_offboard_heartbeat(i, use_pos=True)
                home = self.initial_ned_offset[i] + np.array([0.0, 0.0, 2.0]) + self.start_jitters[i]
                xy_err = np.linalg.norm(self.poses_enu[i][:2] - home[:2])
                z_transit = 2.9 if (i == 1 and xy_err > 0.60) else 2.0
                target = np.array([home[0], home[1], z_transit])
                self._publish_setpoint(i, pos_enu=target)
                self.v_cmd_enu[i] = self.vels_enu[i].copy()
            settled = all(
                np.linalg.norm(self.poses_enu[i] - (self.initial_ned_offset[i] + np.array([0.0, 0.0, 2.0]) + self.start_jitters[i])) < 0.35
                and np.linalg.norm(self.vels_enu[i]) < 0.25
                for i in range(1, self.num_drones + 1)
            )
            if (self.phase_ticks >= 120 and settled) or self.phase_ticks >= 400:
                self.phase = "MISSION"
                self.phase_ticks = 0
            return

        # MISSION PHASE
        t_mission = self.phase_ticks * self.dt
        in_jam = self.jam_start <= t_mission <= self.jam_end
        aoi_ms = self.jam_aoi_ms if in_jam else self.nominal_aoi_ms
        aoi_ticks = max(1, int(round((aoi_ms / 1000.0) / self.dt)))

        min_pair_dist = float(np.linalg.norm(self.poses_enu[1] - self.poses_enu[2]))
        self.min_d_overall = min(self.min_d_overall, min_pair_dist)

        all_at_goal = all(
            np.linalg.norm(self.poses_enu[i][:2] - (self.base_goals_enu[i] + self.goal_jitters[i])[:2]) < 0.50
            for i in range(1, self.num_drones + 1)
        )
        if all_at_goal:
            if self.goal_time_s is None:
                self.goal_time_s = t_mission
            self.post_goal_ticks += 1

        for i in range(1, self.num_drones + 1):
            p_i = self.poses_enu[i]
            v_i = self.vels_enu[i]
            goal_i = self.base_goals_enu[i] + self.goal_jitters[i]
            u_nom = np.clip(self.kp * (goal_i - p_i) - self.kd * v_i, -5.0, 5.0)

            neighbors = []
            for j in range(1, self.num_drones + 1):
                if j == i:
                    continue
                hist_j = self.history[j]
                if len(hist_j) == 0:
                    p_j_stale, v_j_stale = self.poses_enu[j].copy(), self.vels_enu[j].copy()
                else:
                    idx_back = min(len(hist_j) - 1, aoi_ticks)
                    p_j_stale, v_j_stale = hist_j[-1 - idx_back]
                neighbors.append({
                    "id": j, "pos": p_j_stale.copy(), "vel": v_j_stale.copy(), "aoi_ticks": aoi_ticks
                })

            if self.controller_type == "code_cbf" and self.phase_ticks > 1:
                p_nbrs_real = {j: self.poses_enu[j] for j in range(1, self.num_drones + 1) if j != i}
                v_nbrs_real = {j: self.vels_enu[j] for j in range(1, self.num_drones + 1) if j != i}
                self.filters[i].record_step_evolution(p_i, v_i, p_nbrs_real, v_nbrs_real)

            if self.controller_type == "code_cbf":
                u_safe, delta_val, solve_ms, telemetry = self.filters[i].filter_control(
                    p_i, v_i, u_nom, goal_i, neighbors
                )
                q_dict = telemetry.get("q_hat_margins", {})
                q_hat = max(q_dict.values()) if q_dict else 0.0
            else:
                u_safe, delta_val, solve_ms = self.filters[i].filter_control(p_i, v_i, u_nom, neighbors)
                q_hat = 1.024 if self.controller_type == "offline_conformal" else (0.65 if self.controller_type == "racbf" else 0.0)

            self.solve_times.append(solve_ms)
            self.max_qhat = max(self.max_qhat, q_hat)
            self.total_effort += float(np.sum(u_safe ** 2)) * self.dt

            gust = np.zeros(3)
            if self.gust_amp > 0.0 and 0.8 <= t_mission <= 3.2:
                gust = np.array([
                    self.gust_amp * math.sin(2.5 * t_mission + i),
                    self.gust_amp * 0.65 * math.cos(3.0 * t_mission),
                    0.0,
                ])
            u_applied = self.thrust_scale * u_safe + gust

            self.v_cmd_enu[i] = self.v_cmd_enu[i] + u_applied * self.dt
            speed = np.linalg.norm(self.v_cmd_enu[i])
            if speed > self.v_lim:
                self.v_cmd_enu[i] = self.v_cmd_enu[i] * (self.v_lim / speed)

            self._publish_offboard_heartbeat(i, use_pos=False)
            self._publish_setpoint(i, vel_enu=self.v_cmd_enu[i])

            if self.csv_writer is not None:
                self.csv_writer.writerow([
                    f"{t_mission:.3f}", i,
                    f"{p_i[0]:.4f}", f"{p_i[1]:.4f}", f"{p_i[2]:.4f}",
                    f"{v_i[0]:.4f}", f"{v_i[1]:.4f}", f"{v_i[2]:.4f}",
                    f"{u_safe[0]:.4f}", f"{u_safe[1]:.4f}", f"{u_safe[2]:.4f}",
                    f"{min_pair_dist:.4f}", f"{q_hat:.4f}", f"{aoi_ms:.1f}", f"{solve_ms:.3f}"
                ])

        if t_mission >= self.mission_duration or self.post_goal_ticks >= 35:
            summary = {
                "scenario": self.scenario,
                "controller": self.controller_type,
                "seed": self.current_seed,
                "min_d_m": round(self.min_d_overall, 4),
                "wake_zone": bool(self.min_d_overall < 0.80),
                "safe_breach": bool(self.min_d_overall < 0.50),
                "goal_reached": bool(self.goal_time_s is not None),
                "safe_goal": bool((self.goal_time_s is not None) and (self.min_d_overall >= 0.50)),
                "mission_time_s": round(self.goal_time_s if self.goal_time_s is not None else self.mission_duration, 3),
                "control_effort": round(self.total_effort / self.num_drones, 3),
                "mean_solve_ms": round(float(np.mean(self.solve_times)) if self.solve_times else 0.0, 3),
                "max_qhat": round(self.max_qhat, 4),
            }
            json_path = os.path.join(self.out_dir, f"{self.scenario}__{self.controller_type}__seed{self.current_seed}.json")
            with open(json_path, "w") as jf:
                json.dump(summary, jf, indent=2)
            self.get_logger().info(f"Seed {self.current_seed} done: min_d={summary['min_d_m']:.3f}m wake={summary['wake_zone']} breach={summary['safe_breach']} safe_goal={summary['safe_goal']} t={summary['mission_time_s']}s")

            self.seed_idx += 1
            if self.seed_idx >= len(self.seeds):
                if self.csv_file is not None:
                    self.csv_file.close()
                    self.csv_file = None
                self.done = True
                return

            # Swap roles for even/odd or reset back to start poses
            self._init_seed_state(self.seeds[self.seed_idx])
            self.phase = "RESET"
            self.phase_ticks = 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-drones", type=int, default=2)
    parser.add_argument("--controller", choices=["code_cbf", "offline_conformal", "racbf", "nominal_hocbf"], default="code_cbf")
    parser.add_argument("--scenario", choices=["S1_nominal", "S2_jamming", "S3_compound"], default="S2_jamming")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19")
    parser.add_argument("--out-dir", type=str, default="/media/jarvis/01DB55B559EC9500/Drones/data/px4_sitl_240")
    parser.add_argument("--duration", type=float, default=15.0)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rclpy.init()
    node = MultiUAVPX4Bridge(
        num_drones=args.num_drones,
        controller_type=args.controller,
        scenario=args.scenario,
        seeds=seeds,
        out_dir=args.out_dir,
        mission_duration=args.duration,
    )
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        if node.csv_file is not None:
            node.csv_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
