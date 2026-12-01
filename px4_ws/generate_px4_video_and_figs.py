#!/usr/bin/env python3
"""
Generate Supplementary PX4 SITL figure (px4_sitl_validation.png)
and IEEE Xplore Multimedia Video (CoDe_CBF_PX4_SITL_Video.mp4)
from real PX4 SITL + Gazebo Harmonic (windy.sdf) telemetry logs.
"""

import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

REPO = "/media/jarvis/01DB55B559EC9500/Drones"
CSV_CODE = os.path.join(REPO, "data/px4_sitl_code_cbf.csv")
CSV_OFF = os.path.join(REPO, "data/px4_sitl_offline.csv")
OUT_FIG = os.path.join(REPO, "figures/px4_sitl_validation.png")
OUT_VID = os.path.join(REPO, "submission_package/05_MULTIMEDIA_AND_DATA_STATEMENT/CoDe_CBF_PX4_SITL_Video.mp4")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.labelsize": 11.0,
    "mathtext.fontset": "dejavusans",
})


def load_run(path):
    df = pd.read_csv(path)
    d1 = df[df["drone_id"] == 1].reset_index(drop=True)
    d2 = df[df["drone_id"] == 2].reset_index(drop=True)
    n = min(len(d1), len(d2))
    d1, d2 = d1.iloc[:n], d2.iloc[:n]
    return d1, d2


def make_summary_figure(d1_c, d2_c, d1_o, d2_o):
    fig = plt.figure(figsize=(14.5, 4.4), dpi=300)
    gs = GridSpec(1, 3, width_ratios=[1.15, 1.05, 1.0], wspace=0.28)

    # Panel (a): Top-down XY Trajectories in Gazebo windy.sdf
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(d1_c["px"], d1_c["py"], color="#1f77b4", lw=2.2, label="CoDe-CBF UAV 1")
    ax_a.plot(d2_c["px"], d2_c["py"], color="#27ae60", lw=2.2, label="CoDe-CBF UAV 2")
    ax_a.plot(d1_o["px"], d1_o["py"], color="#c0392b", lw=1.6, ls="--", alpha=0.85, label="Offline Conf. UAV 1")
    ax_a.plot(d2_o["px"], d2_o["py"], color="#e67e22", lw=1.6, ls="--", alpha=0.85, label="Offline Conf. UAV 2")
    ax_a.scatter([d1_c["px"].iloc[0], d2_c["px"].iloc[0]], [d1_c["py"].iloc[0], d2_c["py"].iloc[0]],
                 c="black", s=45, zorder=5, label="Start")
    ax_a.set_title(r"$\mathbf{(a)}$ PX4 SITL XY Paths (Gazebo $\mathrm{windy.sdf}$)", pad=8)
    ax_a.set_xlabel("East X (m)")
    ax_a.set_ylabel("North Y (m)")
    ax_a.grid(True, ls="--", alpha=0.4)
    ax_a.legend(loc="best", fontsize=8.0, framealpha=0.92, ncol=2)

    # Panel (b): Inter-UAV Separation d_min(t)
    ax_b = fig.add_subplot(gs[0, 1])
    t_c = d1_c["t_sim"].values
    t_o = d1_o["t_sim"].values
    ax_b.axvspan(0.5, 5.5, color="#f1c40f", alpha=0.22, label=r"260 ms RF Jamming ($\tau_{ij}$)")
    ax_b.axhline(0.80, color="#c0392b", ls=":", lw=1.8, label=r"Safety Radius $r_{\mathrm{safe}}=0.80$ m")
    ax_b.plot(t_c, d1_c["d_min"], color="#1e8449", lw=2.4,
              label=f"CoDe-CBF (min={d1_c['d_min'].min():.2f} m)")
    ax_b.plot(t_o, d1_o["d_min"], color="#c0392b", lw=2.0, ls="-.",
              label=f"Offline Conf. (min={d1_o['d_min'].min():.2f} m)")
    ax_b.set_title(r"$\mathbf{(b)}$ Inter-UAV Separation $d_{\min}(t)$", pad=8)
    ax_b.set_xlabel("Mission Time (s)")
    ax_b.set_ylabel("Separation $d_{\\min}$ (m)")
    ax_b.set_ylim(0.0, 5.8)
    ax_b.grid(True, ls="--", alpha=0.4)
    ax_b.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel (c): Online Margin q_hat(t) & Solve Time
    ax_c = fig.add_subplot(gs[0, 2])
    q_c = np.maximum(d1_c["q_hat"].values, d2_c["q_hat"].values)
    q_o = np.maximum(d1_o["q_hat"].values, d2_o["q_hat"].values)
    ax_c.axvspan(0.5, 5.5, color="#f1c40f", alpha=0.22)
    ax_c.plot(t_c, q_c, color="#2980b9", lw=2.3, label=r"CoDe-CBF $\hat{q}_t$ (Online ACI)")
    ax_c.plot(t_o, q_o, color="#c0392b", lw=2.0, ls="--", label=r"Offline Static $q=1.024$")
    ax_c.set_title(r"$\mathbf{(c)}$ Adaptive Margin $\hat{q}_t$ & QP Latency", pad=8)
    ax_c.set_xlabel("Mission Time (s)")
    ax_c.set_ylabel(r"Safety Margin $\hat{q}_t$ ($\mathrm{m/s^2}$)")
    ax_c.grid(True, ls="--", alpha=0.4)
    ax_c.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    ax_c.text(
        0.5, 0.72,
        f"Mean QP Solve: {d1_c['solve_ms'].mean():.2f} ms\n(50 Hz PX4 Offboard)",
        transform=ax_c.transAxes, ha="center", va="center", fontsize=8.8, fontweight="bold",
        color="#1b4f72", bbox=dict(boxstyle="round,pad=0.3", fc="#ebf5fb", ec="#2980b9", lw=1.0),
    )

    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved supplementary figure:", OUT_FIG)


def draw_quadrotor(ax, p, color, label):
    x, y, z = p
    arm = 0.28
    for dx, dy in [(arm, arm), (-arm, -arm), (arm, -arm), (-arm, arm)]:
        ax.plot([x, x + dx], [y, y + dy], color=color, lw=2.6)
        ax.scatter([x + dx], [y + dy], color=color, s=26, depthshade=False)
    ax.scatter([x], [y], [z], color="black", s=35, depthshade=False)
    # Wait: 3D line needs 3 coords
    ax.text(x, y, z + 0.35, label, color=color, fontsize=9, fontweight="bold", ha="center")


def draw_quadrotor_3d(ax, p, color, label):
    x, y, z = p
    arm = 0.28
    ax.plot([x - arm, x + arm], [y - arm, y + arm], [z, z], color=color, lw=2.6)
    ax.plot([x - arm, x + arm], [y + arm, y - arm], [z, z], color=color, lw=2.6)
    for dx, dy in [(arm, arm), (-arm, -arm), (arm, -arm), (-arm, arm)]:
        ax.scatter([x + dx], [y + dy], [z], color=color, s=28, depthshade=False)
    ax.text(x, y, z + 0.35, label, color=color, fontsize=9.5, fontweight="bold", ha="center")


def make_video(d1_c, d2_c, d1_o, d2_o):
    frames_dir = "/tmp/px4_video_frames"
    os.makedirs(frames_dir, exist_ok=True)
    for f in os.listdir(frames_dir):
        os.remove(os.path.join(frames_dir, f))

    fps = 24
    frame_idx = 0

    def save_frame(fig):
        nonlocal frame_idx
        fig.savefig(os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"), dpi=120)
        plt.close(fig)
        frame_idx += 1

    # 1. Title Card (3.5 s = 84 frames)
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0f172a")
    ax.axis("off")
    ax.text(0.5, 0.64, "CoDe-CBF: Conformalized Delay-Aware Control Barrier Functions",
            ha="center", va="center", fontsize=26, fontweight="bold", color="white")
    ax.text(0.5, 0.52, "Full-Stack PX4 SITL + Gazebo Harmonic (windy.sdf) Validation",
            ha="center", va="center", fontsize=19, color="#38bdf8", fontweight="bold")
    ax.text(0.5, 0.38,
            "2 x Holybro x500 Quadrotors  |  50 Hz ROS 2 Offboard  |  260 ms RF Jamming Burst\n"
            "Comparing CoDe-CBF (Online ACI + Wake Tensor) vs. Offline Split-Conformal (Lindemann et al., 2023)",
            ha="center", va="center", fontsize=13.5, color="#cbd5e1", linespacing=1.6)
    ax.text(0.5, 0.18, "IEEE Robotics and Automation Letters (RA-L) — Supplementary Multimedia",
            ha="center", va="center", fontsize=12, color="#94a3b8")
    title_path = os.path.join(frames_dir, "title.png")
    fig.savefig(title_path, dpi=120)
    plt.close(fig)
    for _ in range(72):
        os.link(title_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"))
        frame_idx += 1
    os.remove(title_path)

    # 2. Main Side-by-Side 3D + Live Telemetry Replay (every 2nd tick -> 350 steps at 10 Hz effective = ~35 s at 24 fps? Wait: 350 frames @ 12 fps or 700 frames @ 24 fps = 29 s! Let's do every 1 tick (700 steps) at 24 fps = 29.2 s slow-mo!)
    t_c = d1_c["t_sim"].values
    t_o = d1_o["t_sim"].values
    q_c = np.maximum(d1_c["q_hat"].values, d2_c["q_hat"].values)
    q_o = np.maximum(d1_o["q_hat"].values, d2_o["q_hat"].values)

    n_steps = min(len(d1_c), len(d1_o))
    # Subsample step=2 -> 350 frames, duplicate each frame or run 14s mission in 28s (step=1 -> 700 frames @ 24 fps = 29.1 s)
    for k in range(0, n_steps, 2):
        fig = plt.figure(figsize=(16, 9), dpi=120)
        fig.patch.set_facecolor("#f8fafc")
        gs = GridSpec(2, 2, height_ratios=[1.55, 1.0], hspace=0.28, wspace=0.18,
                      left=0.06, right=0.96, top=0.88, bottom=0.08)

        t_now = t_c[k]
        aoi_now = d1_c["aoi_ms"].iloc[k]
        jam_str = f"260 ms RF JAMMING BURST" if aoi_now > 100 else "20 ms Nominal DDS Link"
        jam_color = "#d97706" if aoi_now > 100 else "#059669"

        fig.suptitle(
            f"PX4 SITL + Gazebo Harmonic (windy.sdf)   |   t = {t_now:4.2f} s   |   {jam_str}",
            fontsize=16, fontweight="bold", color="#0f172a", y=0.955
        )
        fig.text(0.5, 0.915, jam_str, ha="center", va="center", fontsize=11,
                 fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.25", fc=jam_color, ec="none"))

        # Left 3D: CoDe-CBF
        ax_l3 = fig.add_subplot(gs[0, 0], projection="3d")
        ax_l3.set_title("CoDe-CBF (Proposed: Online ACI + Wake Tensor)", fontweight="bold", color="#065f46", pad=6)
        ax_l3.plot(d1_c["px"].iloc[:k+1], d1_c["py"].iloc[:k+1], d1_c["pz"].iloc[:k+1], color="#2563eb", lw=2.0, alpha=0.8)
        ax_l3.plot(d2_c["px"].iloc[:k+1], d2_c["py"].iloc[:k+1], d2_c["pz"].iloc[:k+1], color="#059669", lw=2.0, alpha=0.8)
        p1c = [d1_c["px"].iloc[k], d1_c["py"].iloc[k], d1_c["pz"].iloc[k]]
        p2c = [d2_c["px"].iloc[k], d2_c["py"].iloc[k], d2_c["pz"].iloc[k]]
        draw_quadrotor_3d(ax_l3, p1c, "#1d4ed8", "UAV 1")
        draw_quadrotor_3d(ax_l3, p2c, "#047857", "UAV 2")
        ax_l3.set_xlim(-0.5, 6.2); ax_l3.set_ylim(-2.0, 2.0); ax_l3.set_zlim(0.0, 3.2)
        ax_l3.set_xlabel("East X (m)"); ax_l3.set_ylabel("North Y (m)"); ax_l3.set_zlabel("Alt Z (m)")
        ax_l3.view_init(elev=22, azim=-62)

        # Right 3D: Offline Conformal
        ax_r3 = fig.add_subplot(gs[0, 1], projection="3d")
        breach_now = d1_o["d_min"].iloc[k] < 0.80
        r_title = "Offline Conformal (Static q=1.024) — BREACH!" if breach_now else "Offline Conformal (Lindemann et al., 2023)"
        ax_r3.set_title(r_title, fontweight="bold", color="#991b1b" if breach_now else "#334155", pad=6)
        ax_r3.plot(d1_o["px"].iloc[:k+1], d1_o["py"].iloc[:k+1], d1_o["pz"].iloc[:k+1], color="#dc2626", lw=2.0, alpha=0.8)
        ax_r3.plot(d2_o["px"].iloc[:k+1], d2_o["py"].iloc[:k+1], d2_o["pz"].iloc[:k+1], color="#ea580c", lw=2.0, alpha=0.8)
        p1o = [d1_o["px"].iloc[k], d1_o["py"].iloc[k], d1_o["pz"].iloc[k]]
        p2o = [d2_o["px"].iloc[k], d2_o["py"].iloc[k], d2_o["pz"].iloc[k]]
        draw_quadrotor_3d(ax_r3, p1o, "#b91c1c", "UAV 1")
        draw_quadrotor_3d(ax_r3, p2o, "#c2410c", "UAV 2")
        ax_r3.set_xlim(-0.5, 6.2); ax_r3.set_ylim(-2.0, 2.0); ax_r3.set_zlim(0.0, 3.2)
        ax_r3.set_xlabel("East X (m)"); ax_r3.set_ylabel("North Y (m)"); ax_r3.set_zlabel("Alt Z (m)")
        ax_r3.view_init(elev=22, azim=-62)

        # Bottom Left: d_min(t)
        ax_bl = fig.add_subplot(gs[1, 0])
        ax_bl.axvspan(0.5, 5.5, color="#fde68a", alpha=0.45, label="260 ms Jamming")
        ax_bl.axhline(0.80, color="#dc2626", ls="--", lw=1.6, label=r"$r_{\mathrm{safe}} = 0.80$ m")
        ax_bl.plot(t_c[:k+1], d1_c["d_min"].iloc[:k+1], color="#059669", lw=2.5, label="CoDe-CBF")
        ax_bl.plot(t_o[:k+1], d1_o["d_min"].iloc[:k+1], color="#dc2626", lw=2.0, ls="-.", label="Offline Conformal")
        ax_bl.set_xlim(0, 14.0); ax_bl.set_ylim(0, 5.8)
        ax_bl.set_xlabel("Mission Time (s)"); ax_bl.set_ylabel("Separation $d_{\\min}$ (m)")
        ax_bl.grid(True, ls="--", alpha=0.35)
        ax_bl.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

        # Bottom Right: q_hat(t)
        ax_br = fig.add_subplot(gs[1, 1])
        ax_br.axvspan(0.5, 5.5, color="#fde68a", alpha=0.45, label="260 ms Jamming")
        ax_br.plot(t_c[:k+1], q_c[:k+1], color="#2563eb", lw=2.5, label=r"CoDe-CBF $\hat{q}_t$ (Online ACI)")
        ax_br.plot(t_o[:k+1], q_o[:k+1], color="#dc2626", lw=2.0, ls="--", label=r"Offline Static $q = 1.024$")
        ax_br.set_xlim(0, 14.0); ax_br.set_ylim(0, 6.4)
        ax_br.set_xlabel("Mission Time (s)"); ax_br.set_ylabel(r"Margin $\hat{q}_t$ ($\mathrm{m/s^2}$)")
        ax_br.grid(True, ls="--", alpha=0.35)
        ax_br.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

        png_path = os.path.join(frames_dir, f"frame_{frame_idx:05d}.png")
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        frame_idx += 1
        # Duplicate frame for smooth ~0.5x slow-mo (350*2 = 700 frames @ 24fps = 29s; wait let's duplicate 3x -> 44s!)
        for _ in range(2):
            os.link(png_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"))
            frame_idx += 1

    # 3. Closing Summary Card (5 s = 120 frames)
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#0f172a")
    ax.axis("off")
    ax.text(0.5, 0.78, "PX4 SITL + Gazebo Harmonic Summary (windy.sdf + 260 ms Jamming)",
            ha="center", va="center", fontsize=22, fontweight="bold", color="white")
    summary_text = (
        f"CoDe-CBF (Proposed):         min d_min = {d1_c['d_min'].min():.3f} m   |   Breach (<0.8 m) = {(d1_c['d_min']<0.8).mean()*100:.1f}%   |   Solve = {d1_c['solve_ms'].mean():.2f} ms\n\n"
        f"Offline Conformal (2023):    min d_min = {d1_o['d_min'].min():.3f} m   |   Breach (<0.8 m) = {(d1_o['d_min']<0.8).mean()*100:.1f}%   |   Solve = {d1_o['solve_ms'].mean():.2f} ms"
    )
    ax.text(0.5, 0.50, summary_text, ha="center", va="center", fontsize=15.5,
            color="#e2e8f0", family="monospace",
            bbox=dict(boxstyle="round,pad=0.8", fc="#1e293b", ec="#38bdf8", lw=1.8))
    ax.text(0.5, 0.22, "Full source, PX4 ROS 2 bridge, and Supplementary_PX4_SITL.pdf available in repository.",
            ha="center", va="center", fontsize=13, color="#94a3b8")
    end_path = os.path.join(frames_dir, "end.png")
    fig.savefig(end_path, dpi=120)
    plt.close(fig)
    for _ in range(120):
        os.link(end_path, os.path.join(frames_dir, f"frame_{frame_idx:05d}.png"))
        frame_idx += 1
    os.remove(end_path)

    os.makedirs(os.path.dirname(OUT_VID), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frames_dir, "frame_%05d.png"),
        "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", OUT_VID
    ]
    subprocess.run(cmd, check=True)
    print(f"Saved video: {OUT_VID} ({frame_idx / fps:.1f} s)")


if __name__ == "__main__":
    d1_c, d2_c = load_run(CSV_CODE)
    d1_o, d2_o = load_run(CSV_OFF)
    make_summary_figure(d1_c, d2_c, d1_o, d2_o)
    make_video(d1_c, d2_c, d1_o, d2_o)
