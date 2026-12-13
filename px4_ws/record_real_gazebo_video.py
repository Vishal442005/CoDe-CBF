#!/usr/bin/env python3
"""
Record REAL 3D Gazebo Harmonic (ogre2) camera footage of gz_x500 quadrotors
running full-stack PX4 v1.15.4 SITL (Pass 1: S2_jamming CoDe-CBF vs Nominal HOCBF;
Pass 2: S3_compound CoDe-CBF vs Offline Conformal), and composite side-by-side
above live d_min(t) and q_hat(t) telemetry plots into CoDe_CBF_PX4_SITL_Video.mp4.
"""

import os
import shutil
import subprocess
import sys
import threading
import time
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image as GzImage

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
PX4_DIR = os.path.join(REPO, "PX4-Autopilot")
AGENT_BIN = os.path.join(REPO, "Micro-XRCE-DDS-Agent/build/MicroXRCEAgent")
BRIDGE_PY = os.path.join(REPO, "px4_ws/src/px4_code_cbf_bridge.py")
DATA_240 = os.path.join(REPO, "data/px4_sitl_240")
OUT_VID = os.path.join(REPO, "submission_package/05_MULTIMEDIA_AND_DATA_STATEMENT/CoDe_CBF_PX4_SITL_Video.mp4")
SDF_SRC = os.path.join(PX4_DIR, "Tools/simulation/gz/worlds/windy.sdf")
SDF_CAM = "/tmp/windy_cam.sdf"
TMP_RUN_DIR = "/tmp/px4_vid_run"


def build_cam_sdf():
    sdf = open(SDF_SRC).read()
    # Add visual ground reference grid + start/goal pads + spectator camera
    extra_xml = """
    <model name="arena_markers">
      <static>true</static>
      <link name="link">
        <visual name="pad_a">
          <pose>0 0 0.005 0 0 0</pose>
          <geometry><cylinder><radius>0.42</radius><length>0.01</length></cylinder></geometry>
          <material><ambient>0.1 0.45 0.85 1</ambient><diffuse>0.15 0.55 0.95 1</diffuse></material>
        </visual>
        <visual name="pad_b">
          <pose>5 0 0.005 0 0 0</pose>
          <geometry><cylinder><radius>0.42</radius><length>0.01</length></cylinder></geometry>
          <material><ambient>0.1 0.65 0.35 1</ambient><diffuse>0.15 0.75 0.45 1</diffuse></material>
        </visual>
        <visual name="corridor_line">
          <pose>2.5 0 0.003 0 0 0</pose>
          <geometry><box><size>5.0 0.04 0.004</size></box></geometry>
          <material><ambient>0.85 0.55 0.1 1</ambient><diffuse>0.9 0.6 0.1 1</diffuse></material>
        </visual>
        <visual name="grid_y_m1">
          <pose>2.5 -1.0 0.002 0 0 0</pose>
          <geometry><box><size>7.0 0.02 0.002</size></box></geometry>
          <material><ambient>0.45 0.45 0.45 1</ambient><diffuse>0.5 0.5 0.5 1</diffuse></material>
        </visual>
        <visual name="grid_y_p1">
          <pose>2.5 1.0 0.002 0 0 0</pose>
          <geometry><box><size>7.0 0.02 0.002</size></box></geometry>
          <material><ambient>0.45 0.45 0.45 1</ambient><diffuse>0.5 0.5 0.5 1</diffuse></material>
        </visual>
      </link>
    </model>
    <model name="spectator_cam">
      <static>true</static>
      <pose>2.5 -4.4 3.4 0 0.36 1.5708</pose>
      <link name="link">
        <sensor name="camera" type="camera">
          <always_on>true</always_on>
          <update_rate>24</update_rate>
          <topic>/spectator/image</topic>
          <camera>
            <horizontal_fov>1.18</horizontal_fov>
            <image><width>960</width><height>540</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>200</far></clip>
          </camera>
        </sensor>
      </link>
    </model>
  </world>"""
    open(SDF_CAM, "w").write(sdf.replace("  </world>", extra_xml))


def record_single_run(scenario, controller, tag):
    """Run one real-time PX4 + Gazebo flight and capture timestamped ogre2 RGB frames."""
    cam_dir = f"/tmp/gz_frames_{tag}"
    if os.path.exists(cam_dir):
        shutil.rmtree(cam_dir)
    os.makedirs(cam_dir, exist_ok=True)
    os.makedirs(TMP_RUN_DIR, exist_ok=True)

    env = os.environ.copy()
    env["GZ_SIM_RESOURCE_PATH"] = f"{PX4_DIR}/Tools/simulation/gz/models:{PX4_DIR}/Tools/simulation/gz/worlds"
    env["PX4_GZ_WORLDS"] = f"{PX4_DIR}/Tools/simulation/gz/worlds"
    env["GZ_SIM_SERVER_CONFIG_PATH"] = f"{PX4_DIR}/Tools/simulation/gz/server.config"
    env["PX4_SIM_SPEED_FACTOR"] = "1"
    env["PX4_GZ_STANDALONE"] = "1"
    env["PX4_GZ_WORLD"] = "windy"
    env["PX4_SIM_MODEL"] = "gz_x500"

    mission_t0 = {"val": None}
    lock = threading.Lock()
    saved_frames = []  # list of (t_rel, png_path)
    idx_counter = {"n": 0}

    gz_node = Node()

    def img_cb(msg):
        with lock:
            t0 = mission_t0["val"]
            if t0 is None:
                return
            t_rel = time.monotonic() - t0
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3)).copy()
            idx = idx_counter["n"]
            idx_counter["n"] += 1
        p = os.path.join(cam_dir, f"cam_{idx:05d}.png")
        Image.fromarray(arr).save(p)
        with lock:
            saved_frames.append((t_rel, p))

    gz_node.subscribe(GzImage, "/spectator/image", img_cb)

    procs = []
    try:
        procs.append(subprocess.Popen([AGENT_BIN, "udp4", "-p", "8888"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env))
        procs.append(subprocess.Popen(["gz", "sim", "-r", "-s", SDF_CAM], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env))
        for _ in range(30):
            out = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, env=env)
            if "/world/windy/clock" in out.stdout:
                break
            time.sleep(0.5)

        env1 = env.copy()
        env1["PX4_GZ_MODEL_POSE"] = "0,0,0,0,0,0"
        procs.append(subprocess.Popen(
            [f"{PX4_DIR}/build/px4_sitl_default/bin/px4", "-i", "1", "-d", f"{PX4_DIR}/build/px4_sitl_default/etc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env1
        ))
        time.sleep(2.0)

        env2 = env.copy()
        env2["PX4_GZ_MODEL_POSE"] = "5,0,0,0,0,3.14159"
        procs.append(subprocess.Popen(
            [f"{PX4_DIR}/build/px4_sitl_default/bin/px4", "-i", "2", "-d", f"{PX4_DIR}/build/px4_sitl_default/etc"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env2
        ))
        time.sleep(3.5)

        dur = 12.0 if scenario == "S3_compound" else 10.0
        cmd = (
            f"source /opt/ros/humble/setup.bash && "
            f"source {REPO}/px4_ws/install/setup.bash && "
            f"python3 -u {BRIDGE_PY} --num-drones 2 --controller {controller} "
            f"--scenario {scenario} --seeds '0' --out-dir {TMP_RUN_DIR} --duration {dur}"
        )
        p_bridge = subprocess.Popen(
            ["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        procs.append(p_bridge)
        t_start_wait = time.monotonic()
        for line in p_bridge.stdout:
            print(f"[{tag}] {line.rstrip()}", flush=True)
            if "Armed & Offboard! Starting" in line:
                with lock:
                    mission_t0["val"] = time.monotonic()
            if time.monotonic() - t_start_wait > 60:
                break
        p_bridge.wait(timeout=15)
    finally:
        for p in reversed(procs):
            try:
                p.terminate()
            except Exception:
                pass
        time.sleep(1.0)
        for p in reversed(procs):
            try:
                p.kill()
            except Exception:
                pass
        subprocess.run(["pkill", "-9", "-x", "px4"], check=False)
        subprocess.run(["pkill", "-9", "-x", "MicroXRCEAgent"], check=False)
        subprocess.run(["pkill", "-9", "-f", "gz sim -r"], check=False)
        time.sleep(0.8)

    csv_path = os.path.join(TMP_RUN_DIR, f"{scenario}__{controller}__seed0.csv")
    df = pd.read_csv(csv_path)
    d1 = df[df["drone_id"] == 1].reset_index(drop=True)
    d2 = df[df["drone_id"] == 2].reset_index(drop=True)
    n = min(len(d1), len(d2))
    saved_frames.sort(key=lambda x: x[0])
    print(f"[{tag}] Recorded {len(saved_frames)} Gazebo camera frames, {n} telemetry steps", flush=True)
    return d1.iloc[:n], d2.iloc[:n], saved_frames


def nearest_frame(frames, t_target):
    if not frames:
        return np.zeros((540, 960, 3), dtype=np.uint8)
    times = [f[0] for f in frames]
    idx = int(np.searchsorted(times, t_target))
    idx = min(max(idx, 0), len(frames) - 1)
    return np.asarray(Image.open(frames[idx][1]))


def render_pass_frames(frames_dir, frame_idx, sc_title, base_label, d1_c, d2_c, cam_c, d1_b, d2_b, cam_b, base_q_label, sample_save_path=None):
    t_c = d1_c["t_sim"].values
    t_b = d1_b["t_sim"].values
    q_c = np.maximum(d1_c["q_hat"].values, d2_c["q_hat"].values)
    q_b = np.maximum(d1_b["q_hat"].values, d2_b["q_hat"].values)
    eff_c = np.cumsum((d1_c["ux"]**2 + d1_c["uy"]**2 + d1_c["uz"]**2 + d2_c["ux"]**2 + d2_c["uy"]**2 + d2_c["uz"]**2) * 0.02 * 0.5)
    eff_b = np.cumsum((d1_b["ux"]**2 + d1_b["uy"]**2 + d1_b["uz"]**2 + d2_b["ux"]**2 + d2_b["uy"]**2 + d2_b["uz"]**2) * 0.02 * 0.5)

    n_steps = max(len(d1_c), len(d1_b))
    t_max = max(float(t_c[-1]), float(t_b[-1]))
    step_indices = list(range(0, n_steps, 3))
    if step_indices[-1] != n_steps - 1:
        step_indices.append(n_steps - 1)

    for idx_pos, k in enumerate(step_indices):
        kc = min(k, len(d1_c) - 1)
        kb = min(k, len(d1_b) - 1)
        t_c_now = float(t_c[kc])
        t_b_now = float(t_b[kb])
        t_now = max(t_c_now, t_b_now)

        fig = plt.figure(figsize=(16, 9), dpi=120)
        fig.patch.set_facecolor("#f8fafc")
        gs = GridSpec(2, 2, height_ratios=[1.48, 1.0], hspace=0.25, wspace=0.14,
                      left=0.055, right=0.965, top=0.87, bottom=0.075)

        aoi_now = d1_c["aoi_ms"].iloc[kc]
        jam_str = "260 ms RF JAMMING BURST (tau_ij = 260 ms)" if aoi_now > 100 else "20 ms Nominal DDS Link"
        jam_color = "#d97706" if aoi_now > 100 else "#059669"

        fig.suptitle(f"{sc_title}   |   t = {t_now:4.2f} s", fontsize=15.5, fontweight="bold", color="#0f172a", y=0.96)
        fig.text(0.5, 0.915, jam_str, ha="center", va="center", fontsize=11.5,
                 fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.25", fc=jam_color, ec="none"))

        # Top Left: Real Gazebo Camera (CoDe-CBF)
        ax_l3 = fig.add_subplot(gs[0, 0])
        ax_l3.imshow(nearest_frame(cam_c, t_c_now))
        ax_l3.axis("off")
        d_c_now = d1_c["d_min"].iloc[kc]
        ax_l3.set_title(f"CoDe-CBF (Gazebo 3D)  |  d_min = {d_c_now:.2f} m  |  Effort = {eff_c.iloc[kc]:.0f}",
                        fontweight="bold", color="#065f46", pad=6, fontsize=12.2)

        # Top Right: Real Gazebo Camera (Baseline)
        ax_r3 = fig.add_subplot(gs[0, 1])
        ax_r3.imshow(nearest_frame(cam_b, t_b_now))
        ax_r3.axis("off")
        d_b_now = d1_b["d_min"].iloc[kb]
        d_b_min_sofar = float(d1_b["d_min"].iloc[:kb+1].min())
        if d_b_min_sofar < 0.50:
            r_title = f"{base_label} (Gazebo 3D)  |  SAFE BREACH (<0.50 m)! min d = {d_b_min_sofar:.2f} m"
            r_col = "#991b1b"
        elif d_b_min_sofar < 0.80:
            r_title = f"{base_label} (Gazebo 3D)  |  WAKE ENTRY (<0.80 m) | min d = {d_b_min_sofar:.2f} m"
            r_col = "#b45309"
        else:
            r_title = f"{base_label} (Gazebo 3D)  |  d_min = {d_b_now:.2f} m  |  Effort = {eff_b.iloc[kb]:.0f}"
            r_col = "#334155"
        ax_r3.set_title(r_title, fontweight="bold", color=r_col, pad=6, fontsize=12.2)

        # Bottom Left: d_min(t)
        ax_bl = fig.add_subplot(gs[1, 0])
        ax_bl.axvspan(0.3, 5.2, color="#fde68a", alpha=0.45, label="260 ms Jamming")
        ax_bl.axhline(0.80, color="#d97706", ls="--", lw=1.8, label="Wake Limit (0.80 m)")
        ax_bl.axhline(0.50, color="#991b1b", ls=":", lw=1.8, label="Safety Limit (0.50 m)")
        ax_bl.plot(t_c[:kc+1], d1_c["d_min"].iloc[:kc+1], color="#059669", lw=2.6, label="CoDe-CBF (Safe)")
        ax_bl.plot(t_b[:kb+1], d1_b["d_min"].iloc[:kb+1], color="#dc2626", lw=2.2, ls="-.", label=base_label)
        ax_bl.set_xlim(0, t_max); ax_bl.set_ylim(0, 5.8)
        ax_bl.set_xlabel("Mission Time (s)"); ax_bl.set_ylabel(r"Separation $d_{\min}$ (m)")
        ax_bl.grid(True, ls="--", alpha=0.35)
        ax_bl.legend(loc="upper right", fontsize=8.8, framealpha=0.94, ncol=2)

        # Bottom Right: q_hat(t)
        ax_br = fig.add_subplot(gs[1, 1])
        ax_br.axvspan(0.3, 5.2, color="#fde68a", alpha=0.45, label="260 ms Jamming")
        ax_br.plot(t_c[:kc+1], q_c[:kc+1], color="#2563eb", lw=2.6, label=r"CoDe-CBF $\hat{q}_t$ (Online ACI)")
        ax_br.plot(t_b[:kb+1], q_b[:kb+1], color="#dc2626", lw=2.2, ls="--", label=base_q_label)
        ax_br.set_xlim(0, t_max); ax_br.set_ylim(0, 4.6)
        ax_br.set_xlabel("Mission Time (s)"); ax_br.set_ylabel(r"Safety Margin $\hat{q}_t$ ($\mathrm{m/s^2}$)")
        ax_br.grid(True, ls="--", alpha=0.35)
        ax_br.legend(loc="upper right", fontsize=8.8, framealpha=0.94, ncol=2)

        png_path = os.path.join(frames_dir, f"frame_{frame_idx:05d}.png")
        fig.savefig(png_path, dpi=120)
        if sample_save_path and idx_pos == len(step_indices) // 2:
            fig.savefig(sample_save_path, dpi=120)
        plt.close(fig)
        frame_idx += 1
        for _ in range(2):
            os.link(png_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"))
            frame_idx += 1
    return frame_idx


def main():
    build_cam_sdf()
    d1_s2c, d2_s2c, cam_s2c = record_single_run("S2_jamming", "code_cbf", "s2_code")
    d1_s2n, d2_s2n, cam_s2n = record_single_run("S2_jamming", "nominal_hocbf", "s2_hocbf")
    d1_s3c, d2_s3c, cam_s3c = record_single_run("S3_compound", "code_cbf", "s3_code")
    d1_s3o, d2_s3o, cam_s3o = record_single_run("S3_compound", "offline_conformal", "s3_off")

    agg_df = pd.read_csv(os.path.join(DATA_240, "aggregate_240_summary.csv"))
    frames_dir = "/tmp/px4_video_frames"
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir, exist_ok=True)

    fps = 24
    frame_idx = 0

    # 1. Title Card (3.5 s)
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor("#0f172a"); ax.axis("off")
    ax.text(0.5, 0.68, "CoDe-CBF: Conformalized Delay-Aware Control Barrier Functions",
            ha="center", va="center", fontsize=26, fontweight="bold", color="white")
    ax.text(0.5, 0.56, "240-Run PX4 v1.15.4 + Gazebo Harmonic (gz_x500) SITL Validation",
            ha="center", va="center", fontsize=19, color="#38bdf8", fontweight="bold")
    ax.text(0.5, 0.39,
            "2 x Holybro x500 (gz_x500, 0.225 m arm / 0.50 m rotor span)  |  50 Hz ROS 2 Offboard (20 ms budget)\n"
            "Safety Limit r_safe = 0.50 m (alpha = 0.05)  |  Wake Limit r_wake = 0.80 m (0.30 m tip clearance)\n"
            "Live Gazebo Ogre2 3D Camera Feeds: Pass 1 (S2 vs. Nominal HOCBF) & Pass 2 (S3 vs. Offline Conformal)",
            ha="center", va="center", fontsize=13.5, color="#e2e8f0", linespacing=1.65)
    ax.text(0.5, 0.16, "IEEE Robotics and Automation Letters (RA-L) — Supplementary Multimedia",
            ha="center", va="center", fontsize=12.5, color="#94a3b8")
    title_path = os.path.join(frames_dir, "title.png")
    fig.savefig(title_path, dpi=120); plt.close(fig)
    for _ in range(84):
        os.link(title_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png")); frame_idx += 1
    os.remove(title_path)

    # 2. Pass 1 & Pass 2 with real Gazebo 3D camera footage
    frame_idx = render_pass_frames(
        frames_dir, frame_idx,
        "Pass 1 — PX4 SITL S2: 260 ms RF Jamming (windy.sdf, Seed 0)",
        "Nominal HOCBF",
        d1_s2c, d2_s2c, cam_s2c, d1_s2n, d2_s2n, cam_s2n,
        r"Nominal HOCBF ($q = 0.0\ \mathrm{m/s^2}$)",
    )
    frame_idx = render_pass_frames(
        frames_dir, frame_idx,
        "Pass 2 — PX4 SITL S3: Compound OOD (260 ms Jam + Gust + 20% Loss, Seed 0)",
        "Offline Conformal",
        d1_s3c, d2_s3c, cam_s3c, d1_s3o, d2_s3o, cam_s3o,
        r"Offline Static $q = 1.024\ \mathrm{m/s^2}$",
        sample_save_path="/tmp/real_gz_mid_check.png",
    )

    # 3. Closing 240-Run Summary Card (6.0 s)
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor("#0f172a"); ax.axis("off")
    ax.text(0.5, 0.89, "240-Run PX4 SITL + Gazebo Harmonic Summary (N = 20 Seeds/Scenario, 4 Controllers)",
            ha="center", va="center", fontsize=19, fontweight="bold", color="white")
    ctrl_names = {
        "code_cbf": "CoDe-CBF (Prop.)",
        "offline_conformal": "Offline Conf.",
        "racbf": "RaCBF (w=0.65)",
        "nominal_hocbf": "Nominal HOCBF",
    }
    lines = ["Scenario     Controller        SafeBr(<0.5m) Wake(<0.8m) Med d [IQR]   SafeGoal%  Time(s)    Solve(ms) p-val(Wilc.)"]
    lines.append("-" * 114)
    for _, r in agg_df.iterrows():
        cn = ctrl_names[r["controller"]]
        p_str = "--" if pd.isna(r["wilcoxon_p"]) else f"{r['wilcoxon_p']:.4g}"
        t_str = f"{r['time_mean']:.2f}±{r['time_std']:.2f}"
        med_str = f"{r['min_d_med']:.3f}[{r['min_d_iqr']:.3f}]"
        lines.append(
            f"{r['scenario']:<12} {cn:<17} {r['safe_breach_pct']:>5.1f}%        {r['wake_zone_pct']:>5.1f}%      "
            f"{med_str:<13} {r['safe_goal_pct']:>5.1f}%     {t_str:<10} {r['solve_mean_ms']:>5.3f}     {p_str:<10}"
        )
    ax.text(0.5, 0.50, "\n".join(lines), ha="center", va="center", fontsize=9.8,
            color="#e2e8f0", family="monospace", linespacing=1.58,
            bbox=dict(boxstyle="round,pad=0.65", fc="#1e293b", ec="#38bdf8", lw=1.8))
    ax.text(0.5, 0.11, "r_safe = 0.50 m physical barrier | r_wake = 0.80 m downwash buffer (0.30 m tip clear.) | 50 Hz ROS 2 Offboard",
            ha="center", va="center", fontsize=12.0, color="#94a3b8")
    end_path = os.path.join(frames_dir, "end.png")
    fig.savefig(end_path, dpi=120); plt.close(fig)
    for _ in range(144):
        os.link(end_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png")); frame_idx += 1
    os.remove(end_path)

    os.makedirs(os.path.dirname(OUT_VID), exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frames_dir, "frame_%05d.png"),
        "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", OUT_VID
    ], check=True)
    print(f"Saved REAL Gazebo 3D video: {OUT_VID} ({frame_idx / fps:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
