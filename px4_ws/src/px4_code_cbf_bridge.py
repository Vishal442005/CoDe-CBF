#!/usr/bin/env python3
"""
ROS 2 Humble Offboard Bridge for Multi-UAV PX4 SITL (gz_x500).
Connects PX4 EKF2 VehicleLocalPosition & TrajectorySetpoint (50 Hz)
to CoDe-CBF or Offline Split-Conformal safety filter under AoI jamming.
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
from src.code_cbf.baselines import OfflineConformalCBFFilter


def ned_to_enu(vec_ned):
    # [N, E, D] -> [E, N, U]
    return np.array([vec_ned[1], vec_ned[0], -vec_ned[2]], dtype=float)


def enu_to_ned(vec_enu):
    # [E, N, U] -> [N, E, D]
    return np.array([vec_enu[1], vec_enu[0], -vec_enu[2]], dtype=float)


class MultiUAVPX4Bridge(Node):
    def __init__(
        self,
        num_drones=2,
        controller_type="code_cbf",
        scenario="S2_jamming",
        seed=0,
        log_path="/tmp/px4_sitl_log.csv",
        summary_json="/tmp/px4_sitl_summary.json",
        mission_duration=12.0,
    ):
        super().__init__("px4_code_cbf_bridge")
        self.num_drones = num_drones
        self.controller_type = controller_type
        self.scenario = scenario
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.log_path = log_path
        self.summary_json = summary_json
        self.mission_duration = mission_duration
        self.dt = 0.02  # 50 Hz

        if scenario == "S1_nominal":
            self.v_lim = 1.85
            self.kp, self.kd = 1.15, 1.75
            self.jam_start, self.jam_end = 99.0, 99.0
            self.jam_aoi_ms, self.nominal_aoi_ms = 20.0, 20.0
            self.thrust_scale = 1.0
            self.gust_amp = 0.0
        elif scenario == "S2_jamming":
            self.v_lim = 2.05
            self.kp, self.kd = 1.25, 1.65
            self.jam_start, self.jam_end = 0.3, 5.2
            self.jam_aoi_ms, self.nominal_aoi_ms = 260.0, 20.0
            self.thrust_scale = 1.0
            self.gust_amp = 0.0
        else:  # S3_compound: 260 ms jamming + wind gust + 20% thrust deficit
            self.v_lim = 2.00
            self.kp, self.kd = 1.22, 1.65
            self.jam_start, self.jam_end = 0.3, 5.2
            self.jam_aoi_ms, self.nominal_aoi_ms = 260.0, 20.0
            self.thrust_scale = 0.80
            self.gust_amp = 0.30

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

        if num_drones == 2:
            self.spawn_offsets_enu = {
                1: np.array([0.0, 0.0, 0.0]),
                2: np.array([5.0, 0.0, 0.0]),
            }
            self.goals_enu = {
                1: np.array([5.0, 0.0, 2.0]),
                2: np.array([0.0, 0.0, 2.0]),
            }
        else:
            self.spawn_offsets_enu = {
                1: np.array([0.0, 0.0, 0.0]),
                2: np.array([5.0, 0.0, 0.0]),
                3: np.array([0.0, 5.0, 0.0]),
                4: np.array([5.0, 5.0, 0.0]),
            }
            self.goals_enu = {
                1: np.array([5.0, 5.0, 2.0]),
                2: np.array([0.0, 5.0, 2.0]),
                3: np.array([5.0, 0.0, 2.0]),
                4: np.array([0.0, 0.0, 2.0]),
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

        self.filters = {}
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
            if controller_type == "code_cbf":
                self.filters[i] = CoDeCBFFilter(
                    u_max=4.5, v_max=self.v_lim, dt=self.dt, r_safe=0.8,
                    kappa_z=2.0, rho_slack=100.0, lambda_slack=250.0,
                    alpha_target=0.05, gamma=0.035, lambda_aoi=3.0, lambda_tau_adabs=8.0,
                )
            else:
                self.filters[i] = OfflineConformalCBFFilter(
                    q_static=1.024, u_max=4.5, v_max=self.v_lim, dt=self.dt, r_safe=0.8
                )

        self.v_cmd_enu = {i: np.zeros(3) for i in range(1, num_drones + 1)}
        self.tick = 0
        self.mission_tick = 0
        self.mission_started = False
        self.takeoff_ticks = 220  # min 4.4 s hover climb before horizontal swap
        self.min_d_overall = 999.0
        self.goal_time_s = None
        self.total_effort = 0.0
        self.solve_times = []
        self.max_qhat = 0.0
        self.goal_jitters = {
            i: np.array([self.rng.uniform(-0.12, 0.12), self.rng.uniform(-0.12, 0.12), 0.0])
            for i in range(1, num_drones + 1)
        }
        self.start_wall = time.monotonic()
        self.done = False

        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        self.csv_file = open(log_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "t_sim", "drone_id", "px", "py", "pz", "vx", "vy", "vz",
            "ux", "uy", "uz", "d_min", "q_hat", "aoi_ms", "solve_ms"
        ])

        self.timer = self.create_timer(self.dt, self._control_loop)

    def _local_pos_cb(self, idx, msg: VehicleLocalPosition):
        p_ned = np.array([msg.x, msg.y, msg.z], dtype=float)
        v_ned = np.array([msg.vx, msg.vy, msg.vz], dtype=float)
        p_enu_local = ned_to_enu(p_ned)
        v_enu = ned_to_enu(v_ned)
        # PX4 local frame starts at (0,0,0) for each drone's spawn pose; add spawn offset
        if idx not in self.initial_ned_offset:
            # Map known spawn poses: PX4_GZ_MODEL_POSE="x,y,z" in Gazebo ENU/X-North
            # We pass exact spawn ENU offsets via env or standard 5m grid
            self.initial_ned_offset[idx] = self.spawn_offsets_enu.get(idx, np.zeros(3))
        p_global = p_enu_local + self.initial_ned_offset[idx]
        self.poses_enu[idx] = p_global
        self.vels_enu[idx] = v_enu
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

    def _publish_setpoint(self, idx, pos_enu=None, vel_enu=None, acc_enu=None):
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
        if acc_enu is not None:
            a_ned = enu_to_ned(acc_enu)
            msg.acceleration = [float(a_ned[0]), float(a_ned[1]), float(a_ned[2])]
        else:
            msg.acceleration = [math.nan, math.nan, math.nan]
        msg.yaw = 0.0
        self.traj_pubs[idx].publish(msg)

    def _control_loop(self):
        if self.done:
            return

        t_sim = self.tick * self.dt
        self.tick += 1

        # Wait until all drones have reported local position
        if len(self.poses_enu) < self.num_drones:
            for i in range(1, self.num_drones + 1):
                self._publish_offboard_heartbeat(i, use_pos=True)
                self._publish_setpoint(i, pos_enu=np.array([0.0, 0.0, 2.0]) + self.spawn_offsets_enu.get(i, np.zeros(3)))
            return

        # Retry Arm & Offboard every 0.5s until all drones are armed, in Offboard (14), and airborne (>1.2m)
        if not self.mission_started:
            if self.tick % 25 == 0:
                for i in range(1, self.num_drones + 1):
                    if self.nav_states[i] != 14:
                        self._send_vehicle_cmd(i, VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                    if self.arming_states[i] != 2:
                        self._send_vehicle_cmd(i, VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            for i in range(1, self.num_drones + 1):
                self._publish_offboard_heartbeat(i, use_pos=True)
                hover_pos = self.initial_ned_offset[i] + np.array([0.0, 0.0, 2.0])
                self._publish_setpoint(i, pos_enu=hover_pos)
                self.v_cmd_enu[i] = self.vels_enu[i].copy()
            all_ready = (
                self.tick >= self.takeoff_ticks
                and all(self.arming_states[i] == 2 and self.nav_states[i] == 14 and self.poses_enu[i][2] > 1.2 for i in range(1, self.num_drones + 1))
            )
            if all_ready:
                self.mission_started = True
                self.get_logger().info(f"All {self.num_drones} drones ARMED & OFFBOARD at tick={self.tick}, starting swap!")
            return

        self.mission_tick += 1
        t_mission = self.mission_tick * self.dt
        in_jam = self.jam_start <= t_mission <= self.jam_end
        aoi_ms = self.jam_aoi_ms if in_jam else self.nominal_aoi_ms
        aoi_ticks = max(1, int(round((aoi_ms / 1000.0) / self.dt)))

        # Compute pairwise true minimum separation
        min_pair_dist = 999.0
        for i in range(1, self.num_drones + 1):
            for j in range(i + 1, self.num_drones + 1):
                d = float(np.linalg.norm(self.poses_enu[i] - self.poses_enu[j]))
                min_pair_dist = min(min_pair_dist, d)
        self.min_d_overall = min(self.min_d_overall, min_pair_dist)

        all_at_goal = all(
            np.linalg.norm(self.poses_enu[i][:2] - (self.goals_enu[i] + self.goal_jitters[i])[:2]) < 0.55
            for i in range(1, self.num_drones + 1)
        )
        if all_at_goal and self.goal_time_s is None:
            self.goal_time_s = t_mission

        for i in range(1, self.num_drones + 1):
            p_i = self.poses_enu[i]
            v_i = self.vels_enu[i]
            goal_i = self.goals_enu[i] + self.goal_jitters[i]

            # Nominal PD attraction toward goal
            err_p = goal_i - p_i
            u_nom = np.clip(self.kp * err_p - self.kd * v_i, -5.5, 5.5)

            # Build stale neighbor list based on AoI ticks
            neighbors = []
            for j in range(1, self.num_drones + 1):
                if j == i:
                    continue
                hist_j = self.history[j]
                idx_back = min(len(hist_j) - 1, aoi_ticks)
                p_j_stale, v_j_stale = hist_j[-1 - idx_back]
                neighbors.append({
                    "id": j,
                    "pos": p_j_stale.copy(),
                    "vel": v_j_stale.copy(),
                    "aoi_ticks": aoi_ticks,
                })

            # Online ACI step evolution update for CoDe-CBF
            if self.controller_type == "code_cbf" and self.mission_tick > 1:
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
                q_hat = 1.024

            self.solve_times.append(solve_ms)
            self.max_qhat = max(self.max_qhat, q_hat)
            self.total_effort += float(np.sum(u_safe ** 2)) * self.dt

            # Optional non-stationary wind gust + thrust deficit (S3_compound)
            gust = np.zeros(3)
            if self.gust_amp > 0.0 and 0.8 <= t_mission <= 3.2:
                gust = np.array([
                    self.gust_amp * math.sin(2.5 * t_mission + i),
                    self.gust_amp * 0.65 * math.cos(3.0 * t_mission),
                    0.0,
                ])
            u_applied = self.thrust_scale * u_safe + gust

            # Clean velocity integration without artificial damping
            self.v_cmd_enu[i] = self.v_cmd_enu[i] + u_applied * self.dt
            speed = np.linalg.norm(self.v_cmd_enu[i])
            if speed > self.v_lim:
                self.v_cmd_enu[i] = self.v_cmd_enu[i] * (self.v_lim / speed)

            self._publish_offboard_heartbeat(i, use_pos=False)
            self._publish_setpoint(i, vel_enu=self.v_cmd_enu[i], acc_enu=None)

            self.csv_writer.writerow([
                f"{t_mission:.3f}", i,
                f"{p_i[0]:.4f}", f"{p_i[1]:.4f}", f"{p_i[2]:.4f}",
                f"{v_i[0]:.4f}", f"{v_i[1]:.4f}", f"{v_i[2]:.4f}",
                f"{u_safe[0]:.4f}", f"{u_safe[1]:.4f}", f"{u_safe[2]:.4f}",
                f"{min_pair_dist:.4f}", f"{q_hat:.4f}", f"{aoi_ms:.1f}", f"{solve_ms:.3f}"
            ])

        if t_mission >= self.mission_duration:
            summary = {
                "scenario": self.scenario,
                "controller": self.controller_type,
                "seed": self.seed,
                "min_d_m": round(self.min_d_overall, 4),
                "breach": bool(self.min_d_overall < 0.80),
                "goal_reached": bool(self.goal_time_s is not None),
                "mission_time_s": round(self.goal_time_s if self.goal_time_s is not None else self.mission_duration, 3),
                "control_effort": round(self.total_effort / self.num_drones, 3),
                "mean_solve_ms": round(float(np.mean(self.solve_times)) if self.solve_times else 0.0, 3),
                "max_qhat": round(self.max_qhat, 4),
            }
            os.makedirs(os.path.dirname(os.path.abspath(self.summary_json)), exist_ok=True)
            with open(self.summary_json, "w") as jf:
                json.dump(summary, jf, indent=2)
            self.get_logger().info(f"Mission complete: {summary}")
            self.csv_file.flush()
            self.done = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-drones", type=int, default=2)
    parser.add_argument("--controller", choices=["code_cbf", "offline_conformal"], default="code_cbf")
    parser.add_argument("--scenario", choices=["S1_nominal", "S2_jamming", "S3_compound"], default="S2_jamming")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-path", type=str, default="/tmp/px4_sitl_log.csv")
    parser.add_argument("--summary-json", type=str, default="/tmp/px4_sitl_summary.json")
    parser.add_argument("--duration", type=float, default=12.0)
    args = parser.parse_args()

    rclpy.init()
    node = MultiUAVPX4Bridge(
        num_drones=args.num_drones,
        controller_type=args.controller,
        scenario=args.scenario,
        seed=args.seed,
        log_path=args.log_path,
        summary_json=args.summary_json,
        mission_duration=args.duration,
    )
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.csv_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
